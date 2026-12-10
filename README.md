# Colab A2T Studio (`colab-a2t-gui`)

本地零 PyTorch 负担的 **Google Colab FunASR 高精度语音转文字、说话人分离与交互审校桌面客户端**（与 `colab-video-gui` / `colab-minimax-h3-gui` / `colab-qwen4-gui` 采用同构共享底座，与 `tools/colab-bridge` 强隔离共存）。

## 核心特性（v1.0.1）

- **Free / Pro 硬隔离算力调度**：
  - **免费模式（零扣费）**：仅列出并调度 `Free` 账号，绝不静默动用 Pro CCU；支持 **智能路由（≤15 分钟优先 CPU 免排队，>15 分钟优先 T4 + 503 自动回退 CPU）**、**强制免费 CPU（支持指定单个免费账号稳定跑）** 与 **优先免费 T4** 三种策略；支持保热机复用免重装依赖。
  - **Pro 付费模式**：锁定 `Pro` 账号，支持 `T4 / L4 / A100`；默认完片立即停机止费（也可切换为 3 分钟热机宽限自动停机），异常/取消必释放。
  - **多号并行分片**：多文件 + 多账号勾选时按音频时长均衡分片并行转写，单批多文件自动打包 `.zip` 一次上传提速。
- **交互式成品审校台**：
  - 内嵌 `<audio>` / `<video>` 播放器（支持 `0.75x ~ 2.0x` 倍速与 HTTP Range 精准拖动），点击任意时间戳立即跳转回听并自动高亮当前朗读句。
  - **说话人一键批量重命名**（如将 `Speaker 0` 批量替换为真实姓名）、行内文本微调、实时关键词检索。
  - **专属热词本**可视化编辑与持久化，自动注入后续所有转写任务。
  - 一键导出 **`TXT / SRT / VTT / Markdown / JSON`** 五种格式。
- **干净便携外发包**：
  - 运行 `.\export-portable.ps1` 生成零隐私便携包 `dist/Colab-A2T-Studio-Portable.zip`（内置纯源码 `vendor/colab-bridge` 与 `vendor/colab-a2t-engine/funasr_transcribe.py`，不含任何本机 Token、个人热词或音频存档），他人解压后运行 `.\install.ps1` 并在界面右上角 `+ 绑定 Google 账号` 即可独立使用。

## 快速开始（Windows）

```powershell
# 1. 创建隔离 .venv、安装依赖并生成无黑框快捷方式
.\install.ps1 -AlsoDesktop

# 2. 无黑框桌面端启动（独立 Edge/Chrome --app 窗口 + 系统托盘）
wscript.exe .\run-gui.vbs

# 3. 控制台调试启动 / 优雅停止
.\run.ps1
.\stop.ps1

# 4. 打包干净外发便携压缩包
.\export-portable.ps1
```

## 后续路线（v2 预留）

- 超长音视频（1~3 小时会议录音）本地 FFmpeg 自动切片与断点续转（已在任务模型中预留 `chunk_mode` 扩展字段）。
