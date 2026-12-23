[CmdletBinding()]
param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ToolRoot = Split-Path -Parent $PSScriptRoot
$ProfileDir = Join-Path $ToolRoot "data\edge-profile"

if (-not (Test-Path -LiteralPath $ProfileDir -PathType Container)) {
    Write-Output "[OK] edge-profile directory does not exist; nothing to clean."
    exit 0
}

# Safety check: refuse to clean if an Edge instance is actively using this profile
$activeEdge = Get-CimInstance Win32_Process -Filter "Name='msedge.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like "*$ProfileDir*" }
if ($activeEdge) {
    Write-Error "Colab A2T Studio browser window is currently running. Please close it before cleaning caches."
    exit 1
}

# Strict whitelist of regenerable cache directories ONLY.
# NEVER touches Default\Network\Cookies, Login Data, Local Storage, Preferences, or data\jobs.
$CacheRelPaths = @(
    "BrowserMetrics",
    "Crashpad",
    "GrShaderCache",
    "ShaderCache",
    "DawnGraphiteCache",
    "DawnWebGPUCache",
    "GraphiteDawnCache",
    "component_crx_cache",
    "Default\Cache",
    "Default\Code Cache",
    "Default\GPUCache",
    "Default\DawnGraphiteCache",
    "Default\DawnWebGPUCache"
)

[long]$totalBytes = 0
$targets = @()
foreach ($rel in $CacheRelPaths) {
    $full = Join-Path $ProfileDir $rel
    if (Test-Path -LiteralPath $full -PathType Container) {
        $size = (Get-ChildItem -LiteralPath $full -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        if (-not $size) { $size = 0 }
        $totalBytes += [long]$size
        $targets += [pscustomobject]@{ Rel = $rel; Full = $full; SizeMB = [math]::Round($size / 1MB, 2) }
    }
}

if ($targets.Count -eq 0) {
    Write-Output "[OK] No regenerable caches found."
    exit 0
}

foreach ($t in $targets) {
    if ($DryRun) {
        Write-Output ("[DRY-RUN] Would remove {0} ({1} MB)" -f $t.Rel, $t.SizeMB)
    } else {
        Remove-Item -LiteralPath $t.Full -Recurse -Force -ErrorAction SilentlyContinue
        Write-Output ("[CLEANED] {0} ({1} MB)" -f $t.Rel, $t.SizeMB)
    }
}

$totalMB = [math]::Round($totalBytes / 1MB, 2)
if ($DryRun) {
    Write-Output ("Summary (DryRun): {0} cache dirs, ~{1} MB reclaimable. Login state untouched." -f $targets.Count, $totalMB)
} else {
    Write-Output ("Summary: cleaned {0} cache dirs, reclaimed ~{1} MB. Login state untouched." -f $targets.Count, $totalMB)
}
