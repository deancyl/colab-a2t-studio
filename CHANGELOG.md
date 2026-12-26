# 更新日志 (CHANGELOG)

本文件以 **「大白话体验变化 + 底层技术细节」** 双轨记录 Colab A2T Studio 的每次迭代。

---

## v1.2.0 (2026-12-27) — 远端契约修复、多引擎极速升级（SeACo / SenseVoice INT8 / Qwen3-ASR）与 WebUI 全面打磨

本次更新基于全配置闭环测试、WebUI 易用性审计与 2025–2026 开源 ASR 调研，一次性落地了 **P0 阻断修复 + P1 提质提速 + P2 旗舰引擎与细节打磨**（全量回归测试由 `20/20` 扩充至 `25/25` 全部通过）。

### 1. 真实联调双契约阻断修复（P0）
- **彻底解决真机转写“卡空熔断”与“字幕/说话人为空”两个致命问题**：此前单测里用了简化 Mock 数据，掩盖了真实远端脚本与本地解析器之间的格式错位（多行 JSON 状态读成空响应、结果里的 `sentences`/`spk` 字段没被识别导致 SRT/VTT 导出为空）。现在已全面双格式兼容，并补充了真实远端输出固件的回归单测，同时审校台保存字幕改为原子写入防断电写坏文件。
  - *技术细节*：在 `src/modules/a2t/job_manager.py` 新增 `_extract_status_payload()`，使用 `json.JSONDecoder().raw_decode` 解析 `=== FUNASR_TRANSCRIBE_STATUS ===` 后的多行 `indent=2` JSON，同时兼容 `state`/`status`、`log_tail`/`tail`，并将 `crashed_or_exited` 判定为快速失败触发 Pro 停机止费；新增 `_normalize_transcript_segments()` 统一兼容 `sentences`/`segments` 与 `spk`/`speaker`；新增 `_atomic_write_text()`（`.tmp` + `fsync` + `atomic_replace_with_retry`）用于 `save_job_review`。

### 2. 配置校验、零值修复与多词热词保真（P1）
- **乱填配置不再把后续任务搞崩，填 `0` 也不再偷偷变回默认值**：现在保存配置时会严格检查类型、枚举和数值范围，填错了立刻弹明确中文提示；像“空闲 `0` 秒立即停机”“超过 `0` 分钟直接上 T4”这类设置真正按 `0` 生效；同时修复了 `"Google Colab"` 这类含空格热词被拆成两个词的 Bug。
  - *技术细节*：`src/core/desktop_shell.py` 为 `create_shell_app` 增加 `config_validator` 回调，`POST /api/config` 返回 `ignored_keys` 列表并在非法值时返回 HTTP `400`；`src/main.py` 在 `local_override_keys` 新增 `parallel_accounts`、`asr_engine` 并注入 `validate_a2t_config`（排除 `bool` 冒充数字）；`config/config.json` 移除死配置 `heartbeat_interval_sec`；全面修复 `job_manager.py`、`engine_bridge.py`、`router.py`、`runtime_provisioner.py` 中的 `or default` 吞零值问题；热词透传保留 `ASR_HOTWORDS` 同时新增 `ASR_HOTWORDS_B64`（按行 UTF-8 Base64）。
- **音视频支持扩展名全链路统一**：补齐 `.avi`、`.m4v`、`.ts`（共 15 种音视频扩展名），前端 `accept`、后端路由与全部 3 个远端引擎脚本完全对齐，上传压缩包不再静默跳过。

### 3. 五档识别引擎升级：Free CPU 提速、热词增强与旗舰试点（P1 / P2）
- **界面新增大白话「识别引擎」选择器，默认智能帮你挑最优引擎**：
  - `智能推荐`（`auto`）：免费 CPU 自动走轻量极速的 `sherpa`（SenseVoice INT8），GPU 且有热词自动走强热词 `seaco`，其余走经典稳态 `funasr`；
  - `强热词增强`（`seaco`）：原地接入 **SeACo-Paraformer**（零幻觉，专业术语召回显著优于普通 Paraformer-zh）；
  - `Free CPU 极速`（`sherpa`）：独立 **sherpa-onnx** 脚本（`SenseVoice-Small INT8` 自带标点/ITN + `Silero-VAD` + 免 HF Token 说话人分离），免重装 PyTorch，大幅缩短冷启动与 CPU 转写耗时；
  - `旗舰方言/中英`（`qwen3`）：实验性接入 **Qwen3-ASR-1.7B/0.6B + ForcedAligner-0.6B**（含 28s VAD 防幻觉分片与 Prompt 热词偏置；纯 CPU 下主动拦截提示需 GPU）。
  - *技术细节*：`engine_bridge.py` 新增 `VALID_ASR_ENGINES` / `ASR_ENGINE_SCRIPTS` / `resolve_asr_engine()` / `resolve_engine_script()`；配套升级 `tools/colab-bridge/examples/funasr_transcribe.py`（支持 `ASR_ENGINE=auto|funasr|seaco` 与 `ASR_HOTWORDS_B64`），新增 `sherpa_transcribe.py` 与 `qwen3_asr_transcribe.py`（针对 T4 SM75 强制 `torch.float16 + sdpa`，严禁安装 `flash-attn`）；`export-portable.ps1` 同步打包全部 3 个引擎脚本。

### 4. WebUI 易用性、防呆与视觉体验全面打磨（P0 / P1 / P2）
- **高危按钮防误触与三态一致**：「释放全部运行时」与账号卡片单号「释放」均接入统一自定义确认弹窗 `#modalConfirm`（默认焦点在「取消」，显示活跃实例数与在途任务数）；解绑账号、删除任务告别原生 `window.confirm`；「多账号并行」开关重启不再丢失；修复 `formDirty` 锁死，切 Free/Pro 标签页会自动勾选首个可用账号。
- **窄屏不再裁切、断联与丢稿有保护**：新增 `@media (max-width: 1024px)` 单列响应式布局与顶栏折行；纯 CPU / Pro 模式下自动联动禁用无关选项并附说明；`free_cpu_max_minutes` 策略文案动态跟随配置；审校台切历史任务或关页（`beforeunload`）自动防丢稿；轮询连续失败 `≥2` 次弹出顶栏断联横幅（附「立即重连」按钮）。
- **视觉与上传细节**：主按钮对比度加深达 WCAG AA（`#2563eb` / `#047857`）；大文件拖拽/选择上传改用 XHR 显示实时百分比进度条；全部 4 个弹窗补齐 `role="dialog" aria-modal="true"`、`Escape` 键与点击遮罩关闭；去除 `RTF` 等生硬术语与硬编码日期文案。

---

## v1.1.3 (2026-12-24) — 远端计费止损加固、核心底座收口与缓存安全清理

本次更新面向长时运行稳定性与工程可维护性，重点补齐云端挂死自动熔断止费、统一核心底座对齐、独立安全缓存清理工具以及 `job_manager` 模块拆分（全量回归测试由 `18/18` 扩充至 `20/20` 全部通过）。

### 1. Pro 计费防挂死与远端超时熔断（P0）
- **云端转写卡死不再无限干等、也不会白烧 Pro 算力**：以前如果 Colab 远端进程僵死、网络持续闪断或状态文件损坏，本地轮询会一直死等下去，导致 Pro 机器无法自动关机止费；现在内置了“最长等待墙钟上限”和“连续异常自动熔断”，一旦触发立即停止云端实例并明确告知原因。
  - *技术细节*：在 `src/modules/a2t/job_manager.py` 为注入远端的启动/状态查询 `subprocess.run` 分别补齐 `timeout=150` / `timeout=45`（略小于外层 `exec_code` 超时，避免远端留僵尸进程）；在状态轮询循环新增按音视频时长动态计算的 `max_poll_sec` 墙钟上限与连续 `10` 次 RPC 异常/空 payload 熔断，强制进入 `finally:` 触发 Pro `stop_runtime`；同时将免费运行时释放失败由静默 `pass` 改为写入告警日志。
  - *回归验证*：新增 `test_v113_poll_timeout_triggers_pro_stop_runtime` 与 `test_v113_poll_consecutive_errors_circuit_breaker` 专项单测，实测即使关闭 `pro_auto_stop`，超时/熔断失败后仍强制停机止损。

### 2. 核心底座对齐与安全缓存清理（P1）
- **浏览器缓存一键瘦身，绝不动你的登录态和任务数据**：长期使用内置独立 Edge 窗口会累积几十 MB 的浏览器着色器与网页缓存，现在自带安全清理脚本，支持先预览再清理，并会在窗口仍在运行时主动拦截防误删。
  - *技术细节*：新增 `scripts/clean-cache.ps1`（支持 `-DryRun` 预览、通过 `Win32_Process` 检测 `edge-profile` 进程占用），仅按白名单清理 `BrowserMetrics` / `Cache` / `Code Cache` / `GPUCache` / `Dawn*Cache` / `ShaderCache` / `Crashpad`，严禁触碰 `Cookies`、`Login Data`、`Local Storage`、`Preferences` 与 `data/jobs`。
- **与 `colab-studio-core` 核心底座进一步收口**：
  - *技术细节*：同步 `src/core/bridge_adapter.py`（补齐 `atexit` 退出回收）、`bridge_worker_cli.py`、`runtime_pool.py` 与 `src/static/core/studio_shell.js`；保留 `storage_utils.py` 的 60s 线程安全 FFmpeg 缓存与有界目录扫描，并修复 `append_bounded_log` 在小 `max_bytes` 场景下未按比例截断的边界 bug；`src/modules/a2t/router.py` 直接复用 `core.desktop_shell.detect_colab_cli_info`（消除重复实现，保留兼容别名）；`src/core/desktop_shell.py` 保持 `/api/health` 的 `buildStale` / `build_stale` / `needs_restart` 三键契约；`.gitignore` 补充 `.env` / `*.key` / `*.pem` / `credentials.json` 防误提规则。

### 3. 核心调度模块解耦与代码卫生（P2）
- **算力抢占与转写编排彻底解耦，后续迭代更稳更快**：将原本耦合在单个 1,360 行大文件中的“抢卡/领养/排队/降级 CPU”逻辑与“上传/轮询/拉取导出”逻辑清晰拆分，消除了全部 >200 行巨型函数与未使用导入。
  - *技术细节*：新增 `src/modules/a2t/runtime_provisioner.py` 承接 `provision_account_runtime` 与 `_classify_gpu_provision_error`；`job_manager.py` 的 `_run_shard_worker` 拆分为 `_upload_shard_inputs`、`_poll_remote_transcribe`、`_collect_and_export_results` 三个职责单一方法；全库 AST 复检未使用导入为 `0`。

---

## v1.1.2 (2026-12-18) — 全链路体检修复与体验顺畅度大收口

本次更新基于全库端到端深度审计，一次性修复了 14 项影响日常使用顺畅度与稳定性的真实问题（包含 7 项阻断级 Bug、6 项性能/防呆改进与 1 项细节收口），并补齐 7 组自动化回归测试（全量 `18/18` 通过）。

### 1. 界面关键按钮与账号绑定彻底打通
- **一键「释放全部运行时」不再报错**：以前点顶栏「🛑 释放全部运行时」或 412 冲突横幅上的清理按钮会直接弹 404，现在一键即可并发停掉所有已绑定账号的云端实例，安心止费。
  - *技术细节*：在 `src/core/desktop_shell.py` 补齐 `POST /api/runtimes/stop-all` 路由（与 `colab-studio-core` 底座对齐），采用 `ThreadPoolExecutor` 并发逐账号调用 `stop_runtime(..., stop_all_for_account=True)` 并隔离单号异常。
- **新电脑绑定 Google 账号一次成功**：以前点「+ 绑定 Google 账号」生成链接后，界面拿不到授权会话 ID，粘贴授权码永远被拦截；现在授权链接框立即展示、支持一键复制并顺利完成绑定。
  - *技术细节*：修复 `src/static/app.js` 对 `/api/accounts/login/start` 返回值未解包 `res.data` 的契约错位，改为双模兼容解包 `const data = (res && res.data) || res || {}`。

### 2. 审校台“所改即所存、所见即所导出”
- **单人独白模式也能随时保存修改**：以前选「🎧 单人独白 / 课程」关闭说话人分离后，保存按钮跟着说话人栏一起隐藏了，改完错别字没地方点保存；现在「💾 保存审校修订」按钮常驻播放控制栏，任何模式都随时可见。
  - *技术细节*：将 `#btnSaveReview` 从 `#speakerRenameBar` 移至常驻 `.player-controls`（`src/static/index.html`），并新增 `.btn-dirty` 未保存视觉提示。
- **切文件或导出前自动保存，绝不白改**：改完字幕后如果忘了先点保存，直接切到下一个文件标签或点导出 `TXT/SRT/VTT/MD/JSON`，现在会自动先保存再切换/下载。
  - *技术细节*：在 `src/static/app.js` 引入 `state.reviewDirty` 脏状态追踪与 `saveCurrentReview(silent)` 封装，导出与切标签事件前统一 `await saveCurrentReview(true)`。

### 3. 云端抢卡、领养与多账号并发更稳
- **领养已有云端机器不再找错会话**：当账号在云端已有运行中的实例时，直接复用领养后的真实会话名，不会再出现“领养成功但上传音频报找不到运行时”的尴尬。
  - *技术细节*：修复 `src/modules/a2t/job_manager.py` 两处 `adopt_runtime` 分支，改为采用 `bridge_worker_cli.py` 真实返回的 `session_name` 与 `hardware` 字段；同时修正多片 CPU 模式下 `asr-cpu-task-2` 后缀被误覆写的问题。
- **多号并发就算坏了一个分片，其余成品照样保住**：以前 2 个账号同时转 10 个文件，如果其中 1 个号中途出错，另 1 个号已经转完的 5 份文稿也会跟着消失；现在会自动保留所有已完成分片的文稿，进度条也不再忽高忽低乱跳。
  - *技术细节*：在 `A2TJobManager` 中新增 `_shard_progress` 分片进度聚合器；并行回收 `as_completed(futures)` 时独立捕获单片异常，有已完成分片时落盘保留至 `job["results"]` 并在状态中标明部分完成。
- **防手抖双击重复建任务**：快速连点「🚀 开始云端转写」不会再给同一个账号同时发出两份重复任务。
  - *技术细节*：前端新增 `state.submittingJob` 禁用锁；后端将冲突检查迁入 `A2TJobManager.create_job` 的 `self._lock` 临界区，冲突时原子抛出 `JobConflictError` 映射为 HTTP 409，消除 TOCTOU 竞态。

### 4. 速度、磁盘清理与底层可靠性加固
- **没装 FFmpeg 也不卡顿**：以前未安装 FFmpeg 时，每次打开界面或批量拖入文件都会递归扫描整个 `C:\Program Files` 导致界面卡顿数秒；现在加上了 60 秒缓存和受限目录探测，响应毫秒级。
  - *技术细节*：在 `src/core/storage_utils.py` 为 `find_ffmpeg_binaries()` 增加线程安全 TTL 缓存（60s）与有界深度遍历 `_search_exe_bounded()`。
- **历史任务可一键删除，拖拽临时文件自动回收**：历史任务卡片新增删除按钮，删除任务时自动清理它专属的上传临时拷贝（绝不动你的原始本地文件），启动时也会自动清理超过 7 天的孤儿上传缓存。
  - *技术细节*：完善 `delete_job()` 清理 `_fallback_cpu_events` / `_retry_now_events` / `_threads` / `_shard_progress` 与 `data/uploads/` 专属副本；新增 `cleanup_orphan_uploads(max_age_days=7.0)`；前端接通 `DELETE /api/a2t/jobs/{job_id}`。
- **其余底层修复**：
  - 补齐 `src/core/colab_mcp_client.py` 缺失的 `import contextlib`，避免官方 MCP 下载异常时抛出 `NameError` 覆盖真实错误；
  - 修复 `src/modules/a2t/router.py` 中 `_detect_colab_cli_info()` 误调不存在方法导致旧版 `google-colab-cli < 0.8.1` 提醒永不触发的问题（改为调用 `adapter.resolve_runtime_paths()`）；
  - 修复 `/api/system/shutdown` 退出时漏调 `adapter.close()` 导致后台常驻 `--serve` 子进程残留，并移除 `job_mgr.shutdown()` 重复调用；
  - 修复重启后 3 张场景预设卡高亮与实际配置不同步的问题，合并预设点击时的重复配置请求，删除死状态 `pendingJobPayload`。

---

## v1.1.1 (2026-12-18)

- 对齐 `colab-studio-core` 统一底座：托盘右键新增「释放云端 GPU（停止全部算力）」（`on_release_gpu` 回调）；
- 前端新增 `formDirty` 脏表单守卫，防止后台轮询覆盖正在编辑的侧边栏配置，并修复预设保存调用错误；
- 同步更新 `README.md` 与 `11/11` 单元测试。

## v1.1.0 (2026-12-18)

- 引入常驻 `--serve` NDJSON Bridge Worker 进程池，热查询账号/运行时提速 ~16×（~68ms）；
- 新增 3 张傻瓜场景预设卡、低频排队「⚡ 立即重问」、412 冲突可视化引导横幅、账号一键解绑、OAuth 链接一键复制、`/api/health` 代码更新陈旧感知横幅与 2 MB 有界日志。
