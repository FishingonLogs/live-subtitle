"""匯出診斷資料：log、設定與系統資訊打成 zip，家目錄與使用者名稱一律遮罩。"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

from . import __version__, models, paths

GPU_PS = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
          "Get-CimInstance Win32_VideoController | Select Name,DriverVersion,DriverDate | ConvertTo-Json")
TEXT_REMOVED = "<字幕內容已移除，{n} 字>"
SHORT_NAME = 4  # 比這短的名稱只在前後不是英數字時才替換（避免 pc 把 pcie 換掉）
_OLD_FINAL = re.compile(r"^(.*?final #\d+ \[[^\]]*\][^：]*：)(.*)$")  # 舊格式：沒有標記，冒號後全是字幕
_OLD_DROPPED = re.compile(r"""(丟棄辨識結果 )(?:'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""")
_LOG_RECORD = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")


def _short_path(p: str) -> str:
    if sys.platform != "win32":
        return ""
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(p, buf, 1024)
        return buf.value if 0 < n < 1024 else ""
    except Exception:
        return ""


def _forms(c: str) -> set[str]:
    out = {c}
    if any(ord(ch) > 127 for ch in c):
        for fmt in ("\\u{:04x}", "\\u{:04X}"):
            out.add("".join(fmt.format(ord(ch)) if 127 < ord(ch) <= 0xFFFF else ch for ch in c))
    out.add(quote(c))
    out.add(quote(c, safe=""))
    return out


def _mask_pattern() -> re.Pattern | None:
    home = str(Path.home())
    paths_: set[str] = set()
    for v in (home, os.environ.get("USERPROFILE", ""), _short_path(home)):
        if v:
            paths_.update({v, v.replace("\\", "/"), v.replace("\\", "\\\\")})
    names = {n for n in (os.environ.get("USERNAME", ""), Path.home().name) if len(n) >= 2}
    full: set[str] = set()
    for c in paths_:
        full |= _forms(c)
    full = {c for c in full if len(c) >= 2}
    long_names: set[str] = set()
    short_names: set[str] = set()
    for n in names:
        for f in _forms(n):
            (short_names if len(f) < SHORT_NAME else long_names).add(f)
    alts = [re.escape(c) for c in sorted(full | long_names, key=len, reverse=True)]
    alts += [r"(?<![A-Za-z0-9])" + re.escape(c) + r"(?![A-Za-z0-9])" for c in sorted(short_names, key=len, reverse=True)]
    if not alts:
        return None
    return re.compile("|".join(alts), re.IGNORECASE)


def strip_subtitle_text(text: str) -> str:
    """把 log 中標記之後的字幕內容（含接在後面的續行）換成字數說明。"""
    from .core.textproc import LOG_TEXT_MARK

    out: list[str] = []
    cut: list[str] | None = None  # 目前正在吃掉的字幕內容（可能跨行）
    for line in text.split("\n"):
        if cut is not None and not _LOG_RECORD.match(line):
            cut.append(line)
            continue
        if cut is not None:
            out[-1] += TEXT_REMOVED.format(n=len("\n".join(cut).strip()))
            cut = None
        if LOG_TEXT_MARK in line:
            head, _, rest = line.partition(LOG_TEXT_MARK)
            out.append(head)
            cut = [rest]
            continue
        m = _OLD_FINAL.match(line)
        if m:
            out.append(m.group(1))
            cut = [m.group(2)]
            continue
        out.append(_OLD_DROPPED.sub(lambda d: d.group(1) + TEXT_REMOVED.format(n=len(d.group(0)) - len(d.group(1)) - 2), line))
    if cut is not None:
        out[-1] += TEXT_REMOVED.format(n=len("\n".join(cut).strip()))
    return "\n".join(out)


def _gpu_info() -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", GPU_PS], capture_output=True, timeout=15,
                           creationflags=0x08000000 if sys.platform == "win32" else 0)
        out = r.stdout.decode("utf-8", "replace").strip()
        return out or f"（沒有輸出，結束碼 {r.returncode}）{r.stderr.decode('utf-8', 'replace')[:200]}"
    except Exception as e:
        return f"（取得失敗：{type(e).__name__}: {e}）"


def system_text() -> str:
    lines = [f"app 版本：{__version__}", f"免安裝版：{'是' if paths.bundle_dir() else '否'}",
             f"Python：{sys.version}", f"Windows：{platform.platform()}"]
    try:
        from . import hardware

        hw = hardware.detect()
        lines += [f"CPU：{hw.cpu_name}（{hw.physical_cores} 核／{hw.logical_cores} 執行緒）", f"RAM：{hw.ram_gb} GB"]
    except Exception as e:
        lines.append(f"CPU／RAM：取得失敗（{type(e).__name__}: {e}）")
    lines.append("GPU：")
    lines.append(_gpu_info())
    lines.append("模型：")
    for key, spec in models.REGISTRY.items():
        if models.is_downloaded(key):
            kind = "user" if models.local_dir(key) == models.user_dir(key) else "bundle"
            lines.append(f"  {key}（{spec.revision[:12]}）：{kind}")
    return "\n".join(lines) + "\n"


def _default_dest() -> Path:
    try:
        from PySide6.QtCore import QStandardPaths

        d = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
        if d and Path(d).is_dir():
            return Path(d)
    except Exception:
        pass
    return Path.home()


def export(dest_dir: Path | None = None) -> Path:
    dest = Path(dest_dir) if dest_dir else _default_dest()
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"即時字幕-診斷-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    data, cfg = paths.data_dir(), paths.config_dir()
    files: list[Path] = sorted(data.glob("livesub.log*")) + [data / "setup.log", data / "crash.log",
                                                            cfg / "setup.json", cfg / "config.toml"]
    pat = _mask_pattern()

    def mask(text: str) -> str:
        return pat.sub("<USER>", text) if pat else text

    def clean(f: Path) -> str:
        text = f.read_bytes().decode("utf-8", "replace")
        return mask(strip_subtitle_text(text) if f.name.startswith("livesub.log") else text)

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.is_file():
                z.writestr(f.name, clean(f))
        z.writestr("system.txt", mask(system_text()))
    return out


def reveal(path: Path) -> None:
    if sys.platform == "win32":
        subprocess.Popen(f'explorer /select,"{path}"')
