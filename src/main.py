#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab A2T Studio — Standalone Windows Desktop GUI for Cloud FunASR Speech-to-Text & Review.
Assembles the shared `core` shell + pluggable `a2t` module cleanly.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CONFIG_DIR = BASE_DIR / "config"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = SRC_DIR / "static"
CONFIG_FILE = CONFIG_DIR / "config.json"
DEFAULT_HOTWORDS_FILE = CONFIG_DIR / "hotwords.txt"

for _d in (CONFIG_DIR, DATA_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

if sys.stdout is None or sys.stderr is None:
    _null_fp = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _null_fp
    if sys.stderr is None:
        sys.stderr = _null_fp

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.bridge_adapter import ColabBridgeAdapter  # noqa: E402
from core.colab_mcp_client import DEFAULT_COLAB_MCP_ENDPOINT  # noqa: E402
from core.desktop_shell import (  # noqa: E402
    AppShellConfig,
    compute_disk_build_id,
    create_shell_app,
    ensure_valid_stdio,
    launch_edge_app,
    load_shell_config,
    run_desktop_main,
)
from core.storage_utils import append_bounded_log  # noqa: E402
from modules.a2t.engine_bridge import A2TEngineBridge  # noqa: E402
from modules.a2t.job_manager import A2TJobManager  # noqa: E402
from modules.a2t.router import create_a2t_router  # noqa: E402

SHELL_CFG = AppShellConfig(
    app_id="colab-a2t-gui",
    app_title="Colab A2T Studio",
    app_subtitle="云端 FunASR 语音转文字 · 说话人分离 · 交互审校工作台",
    mutex_name="Local\\ColabA2TStudioSingleInstanceMutex",
    default_port=18805,
    tray_icon_name="ColabA2TStudio",
    local_override_keys=(
        "preferred_mode",
        "free_hardware_strategy",
        "free_cpu_max_minutes",
        "pro_gpu",
        "pro_auto_stop",
        "keep_free_warm",
        "use_spk",
        "wait_gpu_enabled",
        "wait_gpu_max_minutes",
        "wait_gpu_fallback_cpu",
    ),
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "port": 18805,
    "colab_bridge_dir": "",
    "engine_dir": "",
    "default_session_name": "asr-studio-task",
    "preferred_mode": "free",
    "free_hardware_strategy": "auto",
    "free_cpu_max_minutes": 15.0,
    "pro_gpu": "T4",
    "pro_auto_stop": True,
    "pro_post_idle_stop_sec": 180,
    "keep_free_warm": True,
    "use_spk": True,
    "wait_gpu_enabled": True,
    "wait_gpu_interval_sec": 60.0,
    "wait_gpu_max_minutes": 30.0,
    "wait_gpu_fallback_cpu": True,
    "poll_interval_sec": 3.5,
    "heartbeat_interval_sec": 150,
    "max_upload_mb": 2048,
    "http_proxy": "",
    "colab_backend": "bridge",
    "colab_mcp_endpoint": DEFAULT_COLAB_MCP_ENDPOINT,
    "colab_mcp_quota_project": "",
}

STARTUP_BUILD_ID = compute_disk_build_id(SRC_DIR)


def create_app(
    config_override: Optional[Dict[str, Any]] = None,
    adapter_override: Any = None,
    config_file: Optional[Path] = None,
    runtime_state_override: Optional[Dict[str, Any]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
):
    """Assemble FastAPI app with decoupled `core` shell + pluggable `a2t` router."""
    active_cfg_file = Path(config_file) if config_file is not None else CONFIG_FILE
    cfg = load_shell_config(active_cfg_file, DATA_DIR, DEFAULT_CONFIG)
    if config_override:
        cfg.update(config_override)

    adapter = adapter_override or ColabBridgeAdapter(
        base_dir=BASE_DIR,
        bridge_dir_override=str(cfg.get("colab_bridge_dir") or ""),
        http_proxy=str(cfg.get("http_proxy") or ""),
        colab_backend=str(cfg.get("colab_backend") or "bridge"),
        colab_mcp_endpoint=str(cfg.get("colab_mcp_endpoint") or DEFAULT_COLAB_MCP_ENDPOINT),
        colab_mcp_quota_project=str(cfg.get("colab_mcp_quota_project") or ""),
    )
    engine = A2TEngineBridge(base_dir=BASE_DIR, engine_dir_override=str(cfg.get("engine_dir") or ""))
    jobs_dir = Path(str(cfg.get("jobs_dir") or (DATA_DIR / "jobs")))
    hotwords_file = Path(str(cfg.get("hotwords_file") or (DATA_DIR / "hotwords.txt")))
    uploads_dir = Path(str(cfg.get("uploads_dir") or (DATA_DIR / "uploads")))

    job_mgr = A2TJobManager(
        adapter=adapter,
        engine=engine,
        jobs_dir=jobs_dir,
        hotwords_file=hotwords_file,
        uploads_dir=uploads_dir,
        default_session_name=str(cfg.get("default_session_name") or "asr-studio-task"),
        poll_interval_sec=float(cfg.get("poll_interval_sec") or 3.5),
        pro_post_idle_stop_sec=float(cfg.get("pro_post_idle_stop_sec", 180.0)),
    )

    rt_state = runtime_state_override if runtime_state_override is not None else {"port": int(cfg.get("port", 18805))}
    logger = log_fn or (lambda msg: print(msg, flush=True))

    app = create_shell_app(
        SHELL_CFG,
        src_dir=SRC_DIR,
        base_dir=BASE_DIR,
        data_dir=DATA_DIR,
        config_file=active_cfg_file,
        static_dir=STATIC_DIR,
        adapter=adapter,
        job_mgr=job_mgr,
        cfg=cfg,
        runtime_state=rt_state,
        startup_build_id=STARTUP_BUILD_ID,
        on_open_gui=lambda url: launch_edge_app(url, app_title=SHELL_CFG.app_title, data_dir=DATA_DIR, log_fn=logger),
        on_cleanup_runtime=None,
    )
    app.include_router(
        create_a2t_router(
            adapter=adapter,
            engine=engine,
            job_mgr=job_mgr,
            data_dir=DATA_DIR,
            default_hotwords_file=DEFAULT_HOTWORDS_FILE,
            cfg=cfg,
        )
    )
    return app


def _install_crash_hook() -> None:
    def _excepthook(exc_type, exc_value, exc_tb):
        tb_txt = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        append_bounded_log(LOGS_DIR / "crash.log", f"UNCAUGHT EXCEPTION:\n{tb_txt}")
        if sys.__excepthook__ is not None:
            sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook


def _release_all_gpu(app) -> None:
    """Release all active Colab runtimes across bound accounts (tray callback)."""
    adapter = getattr(app.state, "adapter", None)
    if adapter is None:
        return
    try:
        data = adapter.list_accounts(refresh_usage=False)
        for acc in (data.get("accounts") or []):
            name = str(acc.get("account") or "").strip()
            if name:
                try:
                    adapter.stop_runtime(account=name, stop_all_for_account=True)
                except Exception:
                    pass
    except Exception:
        pass


def main(argv: Optional[list[str]] = None) -> int:
    ensure_valid_stdio(LOGS_DIR)
    _install_crash_hook()
    return run_desktop_main(
        SHELL_CFG,
        argv=argv,
        data_dir=DATA_DIR,
        logs_dir=LOGS_DIR,
        config_file=CONFIG_FILE,
        default_config=DEFAULT_CONFIG,
        app_factory=lambda cfg, rt_state, log_fn: create_app(
            config_override=cfg,
            config_file=CONFIG_FILE,
            runtime_state_override=rt_state,
            log_fn=log_fn,
        ),
        on_release_gpu=_release_all_gpu,
    )


if __name__ == "__main__":
    raise SystemExit(main())
