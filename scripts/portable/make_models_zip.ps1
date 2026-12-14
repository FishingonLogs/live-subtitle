param(
    [Parameter(Mandatory)][string]$Runtime,
    [string]$OutDir,
    [string]$Keys = 'ov-whisper-base,whisper-base,whisper-small,mt-zh-en,mt-en-zh',
    [string]$Version,
    [string]$ModelsHome
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
if (-not $OutDir) { $OutDir = Join-Path $repo 'dist' }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path
if (-not $Version) {
    $t = Get-Content (Join-Path $repo 'pyproject.toml') -Raw -Encoding UTF8
    if ($t -notmatch '(?m)^version\s*=\s*"([^"]+)"') { throw '讀不到 pyproject version' }
    $Version = $Matches[1]
}
$py = Join-Path (Resolve-Path $Runtime).Path 'python.exe'
if (-not $ModelsHome) { $ModelsHome = Join-Path $repo 'build\models-home' }
New-Item -ItemType Directory -Force $ModelsHome | Out-Null
$home_ = (Resolve-Path $ModelsHome).Path

$env:LIVESUB_BUNDLE_DIR = $null
$env:LIVESUB_HOME = $home_
$env:HF_HUB_OFFLINE = $null
$env:PYTHONPATH = $null; $env:PYTHONHOME = $null; $env:PYTHONNOUSERSITE = '1'
$code = @'
import sys
from livesub import models
for k in sys.argv[1].split(","):
    k = k.strip()
    if not k:
        continue
    if models.is_downloaded(k):
        print("已下載，略過", k, file=sys.stderr)
    else:
        print("下載", k, file=sys.stderr)
        models.download(k, progress=lambda *a: print(*a, file=sys.stderr))
    print("DIR:" + models.user_dir(k).name)
'@
$tmp = Join-Path $repo 'build\download_models.py'
Set-Content -LiteralPath $tmp -Encoding UTF8 -Value $code
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'  # python 的進度寫在 stderr；Stop 會把它當成例外
try { $out = & $py -I $tmp $Keys }
finally { $ErrorActionPreference = $prevEap }
if ($LASTEXITCODE -ne 0) { throw "下載模型失敗（exit $LASTEXITCODE）" }
$dirs = @($out | Where-Object { $_ -like 'DIR:*' } | ForEach-Object { $_.Substring(4) })
if ($dirs.Count -eq 0) { throw '沒有取得任何模型資料夾名稱' }
Write-Host ("打包資料夾：" + ($dirs -join ', '))

$modelsRoot = Join-Path $home_ 'models'
$zip = Join-Path $OutDir "LiveSubtitle-$Version-models.zip"
$zipTmp = "$zip.tmp"
if (Test-Path $zipTmp) { Remove-Item -Force $zipTmp }
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$fs = [IO.File]::Open($zipTmp, 'Create')
$za = New-Object IO.Compression.ZipArchive($fs, [IO.Compression.ZipArchiveMode]::Create, $false, [Text.Encoding]::UTF8)
try {
    $base = (Resolve-Path $modelsRoot).Path.TrimEnd('\')
    foreach ($d in $dirs) {
        $dir = Join-Path $base $d
        if (-not (Test-Path -LiteralPath $dir)) { throw "找不到模型資料夾：$dir" }
        foreach ($f in Get-ChildItem -LiteralPath $dir -Recurse -File -Force) {
            $rel = $f.FullName.Substring($base.Length + 1)
            $skip = $false
            foreach ($seg in ($rel -split '\\')) {
                if ($seg -like '*.partial*' -or $seg -like '*.cache*' -or $seg -like '*.old*') { $skip = $true; break }
            }
            if ($skip) { continue }
            if ($f.Length -ge 2GB) { throw "單檔超過 2 GB：$rel" }
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($za, $f.FullName, 'models/' + ($rel -replace '\\', '/'), [IO.Compression.CompressionLevel]::Optimal)
        }
    }
}
finally { $za.Dispose(); $fs.Dispose() }
$len = (Get-Item $zipTmp).Length
if ($len -ge 2GB) { Remove-Item $zipTmp; throw "zip 超過 2 GB（$([math]::Round($len/1MB)) MB），中止" }
if (Test-Path $zip) { Remove-Item -Force $zip }
Move-Item -LiteralPath $zipTmp $zip
Write-Host ("models zip：{0}（{1:N1} MB）" -f $zip, ($len / 1MB))
