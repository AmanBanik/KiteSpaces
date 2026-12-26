param(
    [string]$Version = "1.0.0",
    [string]$OutDir = "",
    [switch]$SkipBuild,
    [switch]$Offline
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "target\dist"
}

$BundleName = "KiteSpaces-$Version-windows-x64"
$StageDir = Join-Path $RepoRoot "target\pkg-windows\$BundleName"
$ExePath = Join-Path $RepoRoot "target\release\kitespaces.exe"

if (-not $SkipBuild) {
    Write-Host "==> Building release binary (kitespaces.exe)..."
    cargo build --manifest-path (Join-Path $RepoRoot "Cargo.toml") --release -p kite-ui --bin kitespaces
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path $ExePath)) {
    throw "Release binary not found at $ExePath"
}

if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Copy-Item -Force $ExePath (Join-Path $StageDir "kitespaces.exe")

Write-Host "==> Staging PDFium, ONNX Runtime, PP-OCRv4 weights, and branding assets..."
$StageArgs = @(
    (Join-Path $RepoRoot "packaging\scripts\stage_assets.py"),
    "--target-os", "windows",
    "--lib-dir", $StageDir,
    "--share-dir", $StageDir,
    "--repo-root", $RepoRoot
)
if ($Offline) {
    $StageArgs += "--offline-only"
}

$PyExe = Get-Command python -ErrorAction SilentlyContinue
if (-not $PyExe) {
    $PyExe = Get-Command python3 -ErrorAction Stop
}
& $PyExe.Source @StageArgs
if ($LASTEXITCODE -ne 0) { throw "stage_assets.py failed with exit code $LASTEXITCODE" }

$ZipPath = Join-Path $OutDir "$BundleName.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal
(Get-FileHash -Algorithm SHA256 $ZipPath).Hash.ToLower() + "  $BundleName.zip" |
    Set-Content -Encoding Ascii (Join-Path $OutDir "$BundleName.zip.sha256")
Write-Host "==> Built Windows portable ZIP: $ZipPath"

$WixCmd = Get-Command wix -ErrorAction SilentlyContinue
if (-not $WixCmd) {
    throw "WiX CLI ('wix') not found on PATH; install with 'dotnet tool install --global wix'"
}

# Normalize version to 4 numeric components for MSI ProductVersion (e.g. 1.0.0.0)
$CleanSemver = ($Version -replace '^v', '') -split '-' | Select-Object -First 1
$Parts = $CleanSemver.Split('.')
while ($Parts.Count -lt 4) { $Parts += "0" }
$MsiVersion = ($Parts[0..3] -join '.')

$HasProvidersShared = if (Test-Path (Join-Path $StageDir "onnxruntime_providers_shared.dll")) { "1" } else { "0" }
$LicenseRtf = Join-Path $ScriptDir "LICENSE.rtf"
$BannerBmp = Join-Path $ScriptDir "banner.bmp"
$DialogBmp = Join-Path $ScriptDir "dialog.bmp"
foreach ($Asset in @($LicenseRtf, $BannerBmp, $DialogBmp)) {
    if (-not (Test-Path $Asset)) { throw "Missing WiX branding asset: $Asset" }
}
$MsiPath = Join-Path $OutDir "$BundleName.msi"
if (Test-Path $MsiPath) { Remove-Item -Force $MsiPath }

Write-Host "==> Building Windows MSI installer ($MsiPath, version=$MsiVersion)..."
& $WixCmd.Source build (Join-Path $ScriptDir "KitePDF.wxs") `
    -arch x64 `
    -ext WixToolset.UI.wixext `
    -ext WixToolset.Util.wixext `
    -d "StageDir=$StageDir" `
    -d "MsiVersion=$MsiVersion" `
    -d "HasProvidersShared=$HasProvidersShared" `
    -d "LicenseRtf=$LicenseRtf" `
    -d "BannerBmp=$BannerBmp" `
    -d "DialogBmp=$DialogBmp" `
    -o $MsiPath
if ($LASTEXITCODE -ne 0) { throw "wix build failed with exit code $LASTEXITCODE" }

(Get-FileHash -Algorithm SHA256 $MsiPath).Hash.ToLower() + "  $BundleName.msi" |
    Set-Content -Encoding Ascii (Join-Path $OutDir "$BundleName.msi.sha256")
Write-Host "==> Built Windows MSI installer: $MsiPath"
