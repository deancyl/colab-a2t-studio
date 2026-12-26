# ==========================================
# 一键打外发便携压缩包（不含任何个人账号 Token / 本地音频任务 / 个人热词 / .venv）
# 运行完成后生成 tools/colab-a2t-gui/dist/Colab-A2T-Studio-Portable.zip
# ==========================================
param(
    [string]$OutZip = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkspaceRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$BridgeRoot = Join-Path $WorkspaceRoot "tools\colab-bridge"
$DistDir = Join-Path $ScriptDir "dist"
$StageDir = Join-Path $DistDir "stage\Colab-A2T-Studio"

if (-not $OutZip) {
    $OutZip = Join-Path $DistDir "Colab-A2T-Studio-Portable.zip"
}

Push-Location $ScriptDir
try {
    if (Test-Path (Join-Path $DistDir "stage")) {
        Remove-Item (Join-Path $DistDir "stage") -Recurse -Force
    }
    New-Item -ItemType Directory -Path $StageDir -Force | Out-Null

    foreach ($file in @("README.md", "CHANGELOG.md", "requirements.txt", "install.ps1", "create-shortcut.ps1", "run-gui.vbs", "run.ps1", "stop.ps1", ".gitignore")) {
        if (Test-Path (Join-Path $ScriptDir $file)) {
            Copy-Item (Join-Path $ScriptDir $file) -Destination (Join-Path $StageDir $file) -Force
        }
    }

    New-Item -ItemType Directory -Path (Join-Path $StageDir "config") -Force | Out-Null
    Copy-Item (Join-Path $ScriptDir "config\config.json") -Destination (Join-Path $StageDir "config\config.json") -Force
    # 写入干净示例热词模板，绝不携带个人热词
    @(
        "# 每行一个专属热词（以 # 开头的行会被自动忽略）",
        "# 示例：",
        "# FunASR",
        "# Google Colab"
    ) | Set-Content -Path (Join-Path $StageDir "config\hotwords.txt") -Encoding UTF8

    New-Item -ItemType Directory -Path (Join-Path $StageDir "src") -Force | Out-Null
    Copy-Item (Join-Path $ScriptDir "src\*") -Destination (Join-Path $StageDir "src") -Recurse -Force
    Get-ChildItem -Path $StageDir -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force

    if (Test-Path (Join-Path $ScriptDir "scripts\clean-cache.ps1")) {
        New-Item -ItemType Directory -Path (Join-Path $StageDir "scripts") -Force | Out-Null
        Copy-Item (Join-Path $ScriptDir "scripts\clean-cache.ps1") -Destination (Join-Path $StageDir "scripts\clean-cache.ps1") -Force
    }

    # 内置零个人数据的 colab-bridge 纯源码骨架（优先取工作区同级，回退取仓库内置 vendor）
    $BridgeSrcDir = Join-Path $BridgeRoot "src"
    $BridgeCfgExample = Join-Path $BridgeRoot "config\config.example.json"
    if (-not (Test-Path $BridgeSrcDir)) {
        $BridgeSrcDir = Join-Path $ScriptDir "vendor\colab-bridge\src"
        $BridgeCfgExample = Join-Path $ScriptDir "vendor\colab-bridge\config\config.example.json"
    }
    if (Test-Path $BridgeSrcDir) {
        $VendorBridgeSrc = Join-Path $StageDir "vendor\colab-bridge\src"
        $VendorBridgeCfg = Join-Path $StageDir "vendor\colab-bridge\config"
        New-Item -ItemType Directory -Path $VendorBridgeSrc -Force | Out-Null
        New-Item -ItemType Directory -Path $VendorBridgeCfg -Force | Out-Null
        Copy-Item (Join-Path $BridgeSrcDir "*.py") -Destination $VendorBridgeSrc -Force
        if (Test-Path $BridgeCfgExample) {
            Copy-Item $BridgeCfgExample -Destination (Join-Path $VendorBridgeCfg "config.example.json") -Force
        }
    }

    # 内置多引擎语音转文字脚本 (SSOT: funasr_transcribe.py / sherpa_transcribe.py / qwen3_asr_transcribe.py)
    $ExamplesDir = Join-Path $BridgeRoot "examples"
    if (-not (Test-Path (Join-Path $ExamplesDir "funasr_transcribe.py"))) {
        $ExamplesDir = Join-Path $ScriptDir "vendor\colab-a2t-engine"
    }
    $VendorEngineDir = Join-Path $StageDir "vendor\colab-a2t-engine"
    foreach ($engFile in @("funasr_transcribe.py", "sherpa_transcribe.py", "qwen3_asr_transcribe.py")) {
        $srcEng = Join-Path $ExamplesDir $engFile
        if (Test-Path $srcEng) {
            if (-not (Test-Path $VendorEngineDir)) {
                New-Item -ItemType Directory -Path $VendorEngineDir -Force | Out-Null
            }
            Copy-Item $srcEng -Destination (Join-Path $VendorEngineDir $engFile) -Force
        }
    }

    if (Test-Path $OutZip) { Remove-Item $OutZip -Force }
    Compress-Archive -Path "$StageDir\*" -DestinationPath $OutZip -CompressionLevel Optimal
    Remove-Item (Join-Path $DistDir "stage") -Recurse -Force
    Write-Host "[+] 已生成干净便携外发包: $OutZip" -ForegroundColor Green
} finally {
    Pop-Location
}
