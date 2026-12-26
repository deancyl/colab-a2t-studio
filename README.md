# Colab A2T Studio (`colab-a2t-gui`)

本地零 PyTorch 负担的 **Google Colab FunASR 高精度语音转文字、说话人分离与交互审校桌面客户端**（基于统一的 `colab-studio-core` 桌面壳底座构建，独立运行、零隐私残留）。

## 核心特性（v1.2.0）

- **五档识别引擎与一键智能路由**：
  - 支持 **`智能推荐 (auto)` / `经典稳态 (Paraformer-zh)` / `强热词增强 (SeACo-Paraformer)` / `Free CPU 极速 (SenseVoice INT8 + 免 Token 说话人分离)` / `旗舰方言/中英 (Qwen3-ASR 实验，仅 GPU)`** 五档自由切换，默认按硬件与热词自动择优。
  - 全链路支持 15 种音视频扩展名（含 `.avi`、`.m4v`、`.ts`），热词支持 UTF-8 Base64（`ASR_HOTWORDS_B64`）按行透传，完整保留 `"Google Colab"` 等含空格短语。
- **一键场景预设与防覆写表单**：
  - 内置 3 张常用场景预设卡：**🎙️ 会议 / 访谈多人**、**🎧 单人独白 / 课程**、**🧊 零排队纯 CPU**；高级参数默认折叠，无关选项按模式联动禁用并附说明，策略文案动态同步 `free_cpu_max_minutes`。
  - 修复 `formDirty` 切标签锁死问题，支持 `parallel_accounts` / `asr_engine` 持久化与 `POST /api/config` 严格类型/枚举/范围校验（非法值明确返回 HTTP `400` 中文提示）。
- **Free / Pro 硬隔离、高危防呆与断联可见性**：
  - **免费模式（零扣费）**：仅调度 `Free` 账号；**Pro 付费模式**锁定 `Pro` 账号（`T4 / L4 / A100`），支持低频排队等卡、领养已有实例、412 冲突引导与完片自动停机止费。
  - 顶栏「释放全部运行时」与账号卡片单号「释放」、解绑账号、删除任务均接入统一自定义确认弹窗（默认焦点在「取消」）；后台轮询连续失败 `≥2` 次时顶栏展示断联横幅（支持「立即重连」）。
- **高性能持久化底座与系统托盘**：
  - 内置常驻 Bridge Worker 进程池（`--serve` NDJSON 协议隔离），支持独立无地址栏 Edge/Chrome `--app` 窗口、原生 Windows 系统托盘（右键「释放云端 GPU」）、响应式窄屏布局（`@media (max-width: 1024px)`）、大文件 XHR 上传进度条与 2 MB 有界滚动日志。
- **交互式成品审校台**：
  - 内嵌 `<audio>` / `<video>` 播放器（`0.75x ~ 2.0x` 倍速 + HTTP Range 拖动）、点击时间戳跳转、说话人批量重命名、行内微调与关键词检索；切换任务/文件或关页前自动防丢稿；保存采用 `.tmp` + `fsync` + `os.replace` 原子写。
  - 兼容远端多行 JSON 状态（`state`/`log_tail`/`crashed_or_exited`）与 `sentences`/`spk`、`segments`/`speaker` 双产物 Schema，一键导出 **`TXT / SRT / VTT / Markdown / JSON`**。
- **干净便携外发包**：
  - 运行 `.\export-portable.ps1` 生成零隐私便携包 `dist/Colab-A2T-Studio-Portable.zip`（内置纯源码 `vendor/colab-bridge` 与全部 3 个引擎脚本 `funasr_transcribe.py` / `sherpa_transcribe.py` / `qwen3_asr_transcribe.py`，不含任何本机 Token、个人热词或音频存档）。

## 快速开始（Windows）

```powershell
# 1. 创建隔离 .venv、安装依赖并生成无黑框快捷方式
.\install.ps1 -AlsoDesktop

# 2. 无黑框桌面端启动（独立 Edge/Chrome --app 窗口 + 系统托盘）
wscript.exe .\run-gui.vbs

# 3. 控制台调试启动 / 优雅停止
.\run.ps1
.\stop.ps1

# 4. 安全清理浏览器可再生缓存（不触碰登录态与任务存档，可先加 -DryRun 预览）
.\scripts\clean-cache.ps1 -DryRun
.\scripts\clean-cache.ps1

# 5. 打包干净外发便携压缩包
.\export-portable.ps1
```

## 后续路线（v2 预留）

- 超长音视频（1~3 小时会议录音）本地 FFmpeg 自动切片与断点续转（已在任务模型中预留 `chunk_mode` 扩展字段）。
- 多文件批量断点续转（重启后自动跳过已完成文件）。

## 更新日志

详见 [CHANGELOG.md](./CHANGELOG.md)。
