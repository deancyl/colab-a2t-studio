# 创建无黑框桌面快捷方式（指向 wscript.exe run-gui.vbs）
param(
    [switch]$AlsoDesktop
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VbsPath = Join-Path $ScriptDir "run-gui.vbs"
$WshShell = New-Object -ComObject WScript.Shell

function New-AppShortcut([string]$LnkPath) {
    $sc = $WshShell.CreateShortcut($LnkPath)
    $sc.TargetPath = "$env:SystemRoot\System32\wscript.exe"
    $sc.Arguments = "`"$VbsPath`""
    $sc.WorkingDirectory = $ScriptDir
    $sc.Description = "Colab A2T Studio - 云端 FunASR 高精度语音转文字与说话人审校桌面客户端"
    $sc.IconLocation = "$env:SystemRoot\System32\shell32.dll,168"
    $sc.Save()
    Write-Host "[+] 已生成快捷方式: $LnkPath" -ForegroundColor Green
}

New-AppShortcut (Join-Path $ScriptDir "启动 Colab A2T Studio.lnk")
if ($AlsoDesktop) {
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    New-AppShortcut (Join-Path $DesktopDir "Colab A2T Studio.lnk")
}
