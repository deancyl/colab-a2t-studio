# Helper invoked silently by backend to open native Windows multi-file picker
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms
$dlg = New-Object System.Windows.Forms.OpenFileDialog
$dlg.Title = "选择需要转写的音频、视频或 .zip 压缩包（支持多选）"
$dlg.Filter = "音视频或压缩包 (*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.aac;*.mp4;*.mkv;*.mov;*.webm;*.zip)|*.wav;*.m4a;*.mp3;*.flac;*.ogg;*.aac;*.mp4;*.mkv;*.mov;*.webm;*.zip|所有文件 (*.*)|*.*"
$dlg.Multiselect = $true
$dlg.CheckFileExists = $true
$res = $dlg.ShowDialog()
if ($res -eq [System.Windows.Forms.DialogResult]::OK) {
    $out = @{ ok = $true; paths = @($dlg.FileNames) } | ConvertTo-Json -Compress
} else {
    $out = @{ ok = $false; cancelled = $true; paths = @() } | ConvertTo-Json -Compress
}
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Output $out
