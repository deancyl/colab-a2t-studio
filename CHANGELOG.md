# 更新日志 (CHANGELOG)

本文件以 **「大白话体验变化 + 底层技术细节」** 双轨记录 Colab A2T Studio 的每次迭代。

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
