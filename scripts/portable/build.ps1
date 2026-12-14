param(
    [string]$OutDir,
    [switch]$SkipZip,
    [switch]$SkipSmoke
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $OutDir) { $OutDir = Join-Path $repo 'dist' }
$build = Join-Path $repo 'build'
$cache = Join-Path $build 'cache'
New-Item -ItemType Directory -Force $cache, $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

function Step($m) { Write-Host "`n== $m" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what 失敗（exit $LASTEXITCODE）" } }

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) { $uvExe = $uvCmd.Source; $uvPre = @() }
else {
    $pyHost = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyHost) { $pyHost = Get-Item "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" }
    $uvExe = if ($pyHost.PSObject.Properties['Source']) { $pyHost.Source } else { $pyHost.FullName }
    $uvPre = @('-m', 'uv')
}
function Uv { & $uvExe @uvPre @args }

$pyproj = Get-Content (Join-Path $repo 'pyproject.toml') -Raw -Encoding UTF8
if ($pyproj -notmatch '(?m)^version\s*=\s*"([^"]+)"') { throw '讀不到 pyproject version' }
$version = $Matches[1]
$name = "LiveSubtitle-$version"
Write-Host "版本 $version"

$stageRoot = Join-Path $build 'stage'
$stage = Join-Path $stageRoot $name
$runtime = Join-Path $stage 'runtime'
$site = Join-Path $runtime 'Lib\site-packages'
if (Test-Path $stageRoot) { Remove-Item -Recurse -Force $stageRoot }
New-Item -ItemType Directory -Force $stage, $site | Out-Null

Step '取得 embeddable Python 3.12.10'
$pyZipName = 'python-3.12.10-embed-amd64.zip'
$pyZip = Join-Path $cache $pyZipName
if (-not (Test-Path $pyZip)) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $pyTmp = "$pyZip.tmp"
    if (Test-Path $pyTmp) { Remove-Item -Force $pyTmp }
    Invoke-WebRequest -UseBasicParsing -Uri "https://www.python.org/ftp/python/3.12.10/$pyZipName" -OutFile $pyTmp
    Move-Item -LiteralPath $pyTmp $pyZip
}
Expand-Archive -LiteralPath $pyZip -DestinationPath $runtime -Force
foreach ($exe in 'python.exe', 'pythonw.exe', 'python312.dll') {
    $sig = Get-AuthenticodeSignature (Join-Path $runtime $exe)
    $org = $null
    if ($sig.SignerCertificate) {
        foreach ($part in ($sig.SignerCertificate.Subject -split ',\s*(?=[A-Za-z]+=)')) {
            if ($part -match '^O=(.*)$') { $org = $Matches[1].Trim('"') }
        }
    }
    if ($sig.Status -ne 'Valid' -or $org -ne 'Python Software Foundation') {
        throw "$exe 簽章檢查未通過：$($sig.Status) / $($sig.SignerCertificate.Subject)"
    }
    Write-Host "$exe 簽章 Valid：O=$org"
}
$pth = Join-Path $runtime 'python312._pth'
Set-Content -LiteralPath $pth -Encoding ASCII -Value @('python312.zip', '.', 'Lib\site-packages', 'import site')

Step '匯出並安裝依賴'
Push-Location $repo
try {
    Uv export --frozen --no-dev --extra intel --no-emit-project -o (Join-Path $build 'requirements.txt'); Check 'uv export'
    $req = Get-Content (Join-Path $build 'requirements.txt')
    if ($req | Where-Object { $_ -match '^\s*nvidia-' }) { throw 'requirements 含 nvidia-* 套件' }
    Write-Host "requirements 共 $(($req | Where-Object { $_ -match '^[A-Za-z0-9]' }).Count) 個套件"
    Uv pip install --python 3.12 --target $site --no-deps --require-hashes -r (Join-Path $build 'requirements.txt'); Check 'uv pip install'
    $wheelDir = Join-Path $build 'wheel'
    if (Test-Path $wheelDir) { Remove-Item -Recurse -Force $wheelDir }
    Uv build --wheel -o $wheelDir; Check 'uv build'
    $wheel = Get-ChildItem $wheelDir -Filter 'live_subtitle-*.whl' | Select-Object -First 1
    Uv pip install --python 3.12 --target $site --no-deps $wheel.FullName; Check 'uv pip install wheel'
}
finally { Pop-Location }

Step '檢查 .pth'
$pths = Get-ChildItem $site -Filter '*.pth' -ErrorAction SilentlyContinue
if ($pths) {
    foreach ($p in $pths) {
        Write-Host "發現 $($p.Name)："
        Get-Content $p.FullName | ForEach-Object { Write-Host "    $_" }
    }
} else { Write-Host 'site-packages 沒有 .pth 檔' }

Step 'VC++ 執行環境（app-local，一律以 System32 版本覆蓋）'
$vc = 'msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'msvcp140_atomic_wait.dll', 'msvcp140_codecvt_ids.dll',
      'vcruntime140.dll', 'vcruntime140_1.dll', 'concrt140.dll', 'vcomp140.dll'
$vcRequired = 'vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll'
function FileVer($f) { $v = (Get-Item -LiteralPath $f).VersionInfo; [version]('{0}.{1}.{2}.{3}' -f $v.FileMajorPart, $v.FileMinorPart, $v.FileBuildPart, $v.FilePrivatePart) }
foreach ($d in $vc) {
    $src = Join-Path $env:SystemRoot "System32\$d"
    $dst = Join-Path $runtime $d
    if (Test-Path -LiteralPath $src) {
        $sysVer = FileVer $src
        foreach ($other in @($dst) + @(Get-ChildItem (Join-Path $site 'PySide6') -Filter $d -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })) {
            if ((Test-Path -LiteralPath $other) -and (FileVer $other) -gt $sysVer) {
                throw "System32 的 $d（$sysVer）比打包內的 $other（$(FileVer $other)）舊，覆蓋會降版；請先更新這台電腦的 VC++ 執行環境"
            }
        }
        Copy-Item -LiteralPath $src $dst -Force
        Write-Host ("覆蓋：{0}  {1}" -f $d, (Get-Item -LiteralPath $dst).VersionInfo.FileVersion)
    }
    elseif ($vcRequired -contains $d) { throw "System32 缺少必要的 $d" }
    else { Write-Host "System32 沒有：$d" }
}

Step '精簡'
$np = Join-Path $site 'numpy'
if (Test-Path $np) {
    Get-ChildItem $np -Recurse -Directory -Filter 'tests' | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
function DirSize($p) { (Get-ChildItem -LiteralPath $p -Recurse -Force -File | Measure-Object Length -Sum).Sum }
$pyside = Join-Path $site 'PySide6'
if (Test-Path $pyside) {
    $before = DirSize $pyside
    Get-ChildItem $pyside -Recurse -Force -File | Where-Object { $_.Extension -in '.obj', '.lib' } | Remove-Item -Force
    Get-ChildItem $pyside -Recurse -Force -Directory | Where-Object { $_.Name -like 'objects-*' } |
        Sort-Object { $_.FullName.Length } -Descending | ForEach-Object { if (Test-Path $_.FullName) { Remove-Item -Recurse -Force $_.FullName } }
    $qml = Join-Path $pyside 'qml'
    if (Test-Path $qml) { Remove-Item -Recurse -Force $qml }
    Write-Host ("PySide6 精簡刪除 {0:N1} MB" -f (($before - (DirSize $pyside)) / 1MB))
}

Step '編譯啟動器'
$csc = Join-Path $env:SystemRoot 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
& $csc /nologo /target:winexe /optimize+ /codepage:65001 /reference:System.Windows.Forms.dll "/out:$(Join-Path $stage 'LiveSubtitle.exe')" (Join-Path $PSScriptRoot 'Launcher.cs')
Check 'csc'

Step '產生說明與除錯腳本'
$cmd = @'
@echo off
chcp 65001 >nul
set "LIVESUB_BUNDLE_DIR=%~dp0"
if not "%LIVESUB_BUNDLE_DIR:~-2%"==":\" set "LIVESUB_BUNDLE_DIR=%LIVESUB_BUNDLE_DIR:~0,-1%"
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PYTHONHOME=
"%~dp0runtime\python.exe" -m livesub -v %*
pause
'@
Set-Content -LiteralPath (Join-Path $stage 'debug-console.cmd') -Encoding ASCII -Value ($cmd -replace "`r?`n", "`r`n")
$readme = (Get-Content (Join-Path $PSScriptRoot 'README.txt') -Raw -Encoding UTF8).Replace('<版本>', $version)
[IO.File]::WriteAllText((Join-Path $stage 'README.txt'), $readme, (New-Object Text.UTF8Encoding($true)))
New-Item -ItemType Directory -Force (Join-Path $stage 'models') | Out-Null
[IO.File]::WriteAllText((Join-Path $stage 'models\README.txt'),
    "學校或公司網路擋下載時：另外下載 LiveSubtitle-$version-models.zip（不用解壓縮），在第一次設定視窗按「匯入模型包...」選這個 zip 即可。`r`n進階使用者也可以把模型資料夾直接放在這裡（程式只會讀取這個資料夾，不會修改）。`r`n",
    (New-Object Text.UTF8Encoding($true)))
if (-not (Test-Path (Join-Path $repo 'THIRD_PARTY_NOTICES.md'))) { throw '缺少 THIRD_PARTY_NOTICES.md' }
Copy-Item (Join-Path $repo 'THIRD_PARTY_NOTICES.md') $stage
if (Test-Path (Join-Path $repo 'LICENSE')) { Copy-Item (Join-Path $repo 'LICENSE') $stage }

if (-not $SkipSmoke) {
    Step '冒煙測試'
    $smoke = @'
import importlib, pathlib, sys
mods = ["livesub.__main__", "livesub.setup_cli", "PySide6.QtWidgets", "ctranslate2", "faster_whisper",
        "onnxruntime", "openvino", "openvino_genai", "opencc", "av", "sounddevice",
        "truststore", "livesub.ui.firstrun", "livesub.diagnostics", "livesub.core.asr", "sentencepiece", "huggingface_hub"]
for m in mods:
    importlib.import_module(m)
    print("OK import", m)
from livesub.core.textproc import to_traditional
r = to_traditional("软件")
assert r == "軟體", repr(r)
print("OK opencc", r)
import openvino
devs = openvino.Core().available_devices
assert "CPU" in devs, devs
print("OK openvino devices", devs)
import faster_whisper
vad = list((pathlib.Path(faster_whisper.__file__).parent / "assets").glob("*.onnx"))
assert vad, "找不到 silero VAD onnx"
print("OK vad", [v.name for v in vad])
import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtWidgets import QApplication, QWidget
app = QApplication([])
w = QWidget()
w.resize(10, 10)
print("OK QApplication + QWidget")
'@
    $smokePy = Join-Path $build 'smoke_check.py'
    Set-Content -LiteralPath $smokePy -Encoding UTF8 -Value $smoke
    $env:PYTHONPATH = $null; $env:PYTHONHOME = $null; $env:PYTHONNOUSERSITE = '1'; $env:PYTHONDONTWRITEBYTECODE = '1'
    & (Join-Path $runtime 'python.exe') -I $smokePy
    Check '冒煙測試'

    $smokeHome = Join-Path $build 'smoke-home'
    if (Test-Path $smokeHome) { Remove-Item -Recurse -Force $smokeHome }
    New-Item -ItemType Directory -Force $smokeHome | Out-Null
    $env:LIVESUB_HOME = $smokeHome; $env:LIVESUB_BUNDLE_DIR = $stage
    try {
        & (Join-Path $runtime 'python.exe') -I -m livesub --help
        Check 'python -m livesub --help'
    }
    finally { $env:LIVESUB_HOME = $null; $env:LIVESUB_BUNDLE_DIR = $null }
}
Get-ChildItem $stage -Recurse -Force -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force

Step '預先編譯 pyc'
$sizeBefore = DirSize $stage
& (Join-Path $runtime 'python.exe') -I -m compileall -q -j 0 --invalidation-mode unchecked-hash -s $site $site
Check 'compileall'
$sizeAfter = DirSize $stage
Write-Host ("stage 大小：{0:N1} MB -> {1:N1} MB" -f ($sizeBefore / 1MB), ($sizeAfter / 1MB))
$stageLen = $stage.Length
$longest = Get-ChildItem $stage -Recurse -Force | ForEach-Object { $_.FullName.Substring($stageLen + 1) } | Sort-Object Length -Descending | Select-Object -First 1
Write-Host ("stage 內最長相對路徑：{0} 字元：{1}" -f $longest.Length, $longest)


if (-not $SkipZip) {
    Step '壓縮'
    $zip = Join-Path $OutDir "$name-win64.zip"
    $zipTmp = "$zip.tmp"
    if (Test-Path $zipTmp) { Remove-Item -Force $zipTmp }
    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    $fs = [IO.File]::Open($zipTmp, 'Create')
    $za = New-Object IO.Compression.ZipArchive($fs, [IO.Compression.ZipArchiveMode]::Create, $false, [Text.Encoding]::UTF8)
    try {
        $base = $stageRoot.TrimEnd('\')
        foreach ($f in Get-ChildItem $stage -Recurse -File -Force) {
            $rel = $f.FullName.Substring($base.Length + 1).Replace('\', '/')
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($za, $f.FullName, $rel, [IO.Compression.CompressionLevel]::Optimal)
        }
    }
    finally { $za.Dispose(); $fs.Dispose() }
    if (Test-Path $zip) { Remove-Item -Force $zip }
    Move-Item -LiteralPath $zipTmp $zip
    Write-Host ("zip：{0}（{1:N1} MB）" -f $zip, ((Get-Item $zip).Length / 1MB))
}

Step '大小'
Write-Host ("stage 總大小：{0:N1} MB" -f ((DirSize $stage) / 1MB))
Write-Host '前 15 大 site-packages 子資料夾：'
Get-ChildItem $site -Directory | ForEach-Object { [pscustomobject]@{ Name = $_.Name; MB = [math]::Round((DirSize $_.FullName) / 1MB, 1) } } |
    Sort-Object MB -Descending | Select-Object -First 15 | Format-Table -AutoSize | Out-String | Write-Host
