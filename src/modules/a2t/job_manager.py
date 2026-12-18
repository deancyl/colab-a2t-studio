"""Asynchronous Colab A2T job manager: Free/Pro hard isolation, multi-account sharding, ETA polling, and review persistence."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from ...core.bridge_adapter import BridgeAdapterError
    from ...core.storage_utils import atomic_write_json, safe_read_json
    from .engine_bridge import A2TEngineBridge, plan_hardware_route, render_export_content
except (ImportError, ValueError):
    from core.bridge_adapter import BridgeAdapterError  # type: ignore
    from core.storage_utils import atomic_write_json, safe_read_json  # type: ignore
    from modules.a2t.engine_bridge import A2TEngineBridge, plan_hardware_route, render_export_content  # type: ignore


ACTIVE_JOB_STATUSES = frozenset({"queued", "preparing", "provisioning", "waiting_gpu", "uploading", "transcribing", "downloading"})
TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled"})


class JobConflictError(ValueError):
    """Raised atomically when a new job conflicts with active jobs or accounts."""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ts_prefix() -> str:
    return datetime.now().strftime("[%H:%M:%S]")


def _safe_filename(name: str, fallback: str = "audio") -> str:
    base = Path(name or fallback).name
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip(" .")
    return cleaned or fallback


def _classify_gpu_provision_error(msg: str, code: str = "") -> Tuple[str, str]:
    """Classify GPU allocation errors: only true out-of-stock/capacity errors enter waiting_gpu."""
    low = f"{code} {msg}".lower()
    if any(tok in low for tok in ("412", "too many", "too_many_assignments", "too_many_active_runtimes")):
        return (
            "too_many_runtimes",
            "账号活跃运行时已达上限（HTTP 412）：请先在 Colab 网页端断开不用的运行时，或停止本机其它任务后重试。",
        )
    if any(tok in low for tok in ("401", "need_auth", "unauthorized", "invalid_grant", "unauthenticated", "re-authenticate")):
        return (
            "auth",
            "账号登录授权已失效：请重新登录该 Colab 账号后再试。",
        )
    if any(
        tok in low
        for tok in (
            "quota",
            "usage limit",
            "gpu_ineligible",
            "ineligible",
            "denylisted",
            "permission_denied",
            "insufficient",
        )
    ):
        return (
            "quota_or_ineligible",
            "账号额度已用尽或当前规格不可用：请切换其它账号、等待额度恢复或改用免费 CPU。",
        )
    if any(
        tok in low
        for tok in (
            "503",
            "502",
            "504",
            "429",
            "service unavailable",
            "no_runtimes",
            "no runtime",
            "no gpu",
            "capacity",
            "cannot connect to gpu backend",
            "cannot assign",
            "resource_exhausted",
            "resource exhausted",
            "rate_limit",
            "rate limit",
            "temporarily unavailable",
        )
    ):
        return ("out_of_stock", "")
    return ("other", "")


def _is_retryable_gpu_error(msg: str, code: str = "") -> bool:
    return _classify_gpu_provision_error(msg, code)[0] == "out_of_stock"


def _balance_files_across_workers(files: Sequence[Dict[str, Any]], worker_count: int) -> List[List[Dict[str, Any]]]:
    """LPT greedy partitioning so each account gets roughly equal audio duration."""
    n = max(1, min(int(worker_count), len(files)))
    buckets: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    loads: List[float] = [0.0] * n
    sorted_files = sorted(
        files,
        key=lambda f: (float(f.get("duration_sec") or 0.0), float(f.get("size_mb") or 0.0)),
        reverse=True,
    )
    for item in sorted_files:
        idx = min(range(n), key=lambda i: loads[i])
        buckets[idx].append(dict(item))
        weight = float(item.get("duration_sec") or 0.0)
        if weight <= 0:
            weight = max(10.0, float(item.get("size_mb") or 1.0) * 15.0)
        loads[idx] += weight
    return [b for b in buckets if b]


class A2TJobManager:
    """Manages local persisted A2T jobs and coordinates Colab runtimes via ColabBridgeAdapter."""

    def __init__(
        self,
        *,
        adapter: Any,
        engine: A2TEngineBridge,
        jobs_dir: Path,
        hotwords_file: Path,
        uploads_dir: Optional[Path] = None,
        default_session_name: str = "asr-studio-task",
        poll_interval_sec: float = 3.5,
        pro_post_idle_stop_sec: float = 180.0,
    ) -> None:
        self.adapter = adapter
        self.engine = engine
        self.jobs_dir = Path(jobs_dir).resolve()
        self.hotwords_file = Path(hotwords_file).resolve()
        self.uploads_dir = Path(uploads_dir).resolve() if uploads_dir is not None else None
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.default_session_name = default_session_name or "asr-studio-task"
        self.poll_interval_sec = max(1.5, float(poll_interval_sec or 3.5))
        self.pro_post_idle_stop_sec = max(0.0, float(pro_post_idle_stop_sec or 180.0))

        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._fallback_cpu_events: Dict[str, threading.Event] = {}
        self._retry_now_events: Dict[str, threading.Event] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._shard_progress: Dict[str, Dict[int, float]] = {}
        self._idle_stop_timers: Dict[Tuple[str, str], threading.Timer] = {}
        self._load_existing_jobs()
        if self.uploads_dir is not None:
            self.cleanup_orphan_uploads(max_age_days=7.0)

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _job_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _review_file(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "review.json"

    def _load_existing_jobs(self) -> None:
        if not self.jobs_dir.is_dir():
            return
        for sub in sorted(self.jobs_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not sub.is_dir():
                continue
            jf = sub / "job.json"
            if not jf.is_file():
                continue
            data = safe_read_json(jf)
            if not isinstance(data, dict) or not data.get("job_id"):
                continue
            # Mark any previously mid-flight job as failed after unexpected restart
            if data.get("status") in ACTIVE_JOB_STATUSES:
                data["status"] = "failed"
                data["stage_label"] = "客户端重启中断"
                data["error"] = "客户端重启时任务尚未完成，可重新发起转写。"
                data["updated_at"] = _now_iso()
                atomic_write_json(jf, data)
            self._jobs[str(data["job_id"])] = data

    def _save_job_locked(self, job: Dict[str, Any]) -> None:
        job["updated_at"] = _now_iso()
        atomic_write_json(self._job_file(str(job["job_id"])), job)

    def _append_log(self, job_id: str, msg: str) -> None:
        line = f"{_ts_prefix()} {msg}"
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            logs = job.setdefault("logs", [])
            logs.append(line)
            if len(logs) > 800:
                del logs[: len(logs) - 800]
            self._save_job_locked(job)

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job.update(fields)
            self._save_job_locked(job)

    def _update_shard_progress(
        self,
        job_id: str,
        shard_idx: int,
        pct: float,
        *,
        total_shards: int = 1,
        stage_label: str = "",
        eta_sec: Optional[float] = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            prog_map = self._shard_progress.setdefault(job_id, {})
            prog_map[shard_idx] = max(prog_map.get(shard_idx, 0.0), float(pct))
            denom = max(1, int(total_shards), len(prog_map))
            agg_pct = round(sum(prog_map.values()) / denom, 1)
            job["progress_pct"] = min(99.0, max(float(job.get("progress_pct") or 0.0), agg_pct))
            if stage_label:
                job["stage_label"] = stage_label
            if eta_sec is not None:
                job["eta_sec"] = float(eta_sec)
            self._save_job_locked(job)

    def cleanup_orphan_uploads(self, max_age_days: float = 7.0) -> int:
        """Remove stale directories in uploads_dir not referenced by any persisted job."""
        if self.uploads_dir is None or not self.uploads_dir.is_dir():
            return 0
        referenced: set[Path] = set()
        with self._lock:
            for j in self._jobs.values():
                for f in (j.get("files") or []):
                    raw = str((f or {}).get("path") or "").strip()
                    if raw:
                        try:
                            referenced.add(Path(raw).resolve())
                        except OSError:
                            continue
        cutoff = time.time() - max(0.0, float(max_age_days)) * 86400.0
        removed = 0
        for entry in list(self.uploads_dir.iterdir()):
            try:
                resolved = entry.resolve()
                if not resolved.is_relative_to(self.uploads_dir):
                    continue
                if entry.stat().st_mtime >= cutoff:
                    continue
                if entry.is_dir():
                    if any(r.is_relative_to(resolved) for r in referenced):
                        continue
                    shutil.rmtree(entry, ignore_errors=True)
                    removed += 1
                elif entry.is_file() and resolved not in referenced:
                    entry.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        return removed

    def list_jobs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = sorted(
                self._jobs.values(),
                key=lambda j: str(j.get("created_at") or ""),
                reverse=True,
            )[: max(1, int(limit))]
            return [json.loads(json.dumps(j)) for j in items]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job)) if job else None

    def get_active_jobs_summary(self) -> Dict[str, Any]:
        with self._lock:
            active = [j for j in self._jobs.values() if j.get("status") in ACTIVE_JOB_STATUSES]
            accounts: List[str] = []
            for j in active:
                for acc in (j.get("assigned_accounts") or j.get("selected_accounts") or []):
                    if acc and acc not in accounts:
                        accounts.append(str(acc))
            return {
                "count": len(active),
                "job_ids": [str(j["job_id"]) for j in active],
                "accounts": accounts,
            }

    def read_hotwords(self) -> List[str]:
        if not self.hotwords_file.is_file():
            return []
        lines: List[str] = []
        for raw in self.hotwords_file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            lines.append(s)
        return lines

    def create_job(
        self,
        *,
        files: Sequence[Dict[str, Any]],
        mode: str = "free",
        free_strategy: str = "auto",
        free_cpu_max_minutes: float = 15.0,
        pro_gpu: str = "T4",
        selected_accounts: Optional[Sequence[str]] = None,
        available_accounts: Optional[Sequence[Dict[str, Any]]] = None,
        use_spk: bool = True,
        hotwords: Optional[Sequence[str]] = None,
        pro_auto_stop: bool = True,
        keep_free_warm: bool = True,
        parallel_accounts: bool = True,
        wait_gpu_enabled: bool = True,
        wait_gpu_interval_sec: float = 60.0,
        wait_gpu_max_minutes: float = 30.0,
        wait_gpu_fallback_cpu: bool = True,
        force_parallel: bool = False,
        check_conflicts: bool = True,
    ) -> Dict[str, Any]:
        clean_files: List[Dict[str, Any]] = []
        for idx, f in enumerate(files or []):
            p = Path(str(f.get("path") or "")).resolve()
            if not p.is_file():
                raise ValueError(f"输入文件不存在: {p}")
            probed = dict(f)
            probed["index"] = idx
            probed["path"] = str(p)
            probed["name"] = p.name
            clean_files.append(probed)
        if not clean_files:
            raise ValueError("请至少选择一个音视频文件或 .zip 压缩包。")

        total_dur = sum(float(f.get("duration_sec") or 0.0) for f in clean_files)
        route = plan_hardware_route(
            mode=mode,
            free_strategy=free_strategy,
            pro_gpu=pro_gpu,
            total_duration_sec=total_dur,
            free_cpu_max_minutes=free_cpu_max_minutes,
            available_accounts=available_accounts,
            selected_accounts=selected_accounts,
        )
        eligible = list(route["eligible_accounts"])
        if not eligible:
            tier_label = "Pro" if route["mode"] == "pro" else "Free"
            raise ValueError(f"当前没有可用的 {tier_label} 账号，请先在右上角绑定账号或切换模式。")

        hw_words = [str(w).strip() for w in (hotwords if hotwords is not None else self.read_hotwords()) if str(w).strip()]
        job_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        jdir = self._job_dir(job_id)

        job: Dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "stage_label": "排队等待调度",
            "progress_pct": 0.0,
            "eta_sec": route["estimated_sec"],
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
            "finished_at": "",
            "mode": route["mode"],
            "free_strategy": free_strategy,
            "pro_gpu": pro_gpu,
            "primary_gpu": route["primary_gpu"],
            "fallback_chain": route["fallback_chain"],
            "route_reason": route["reason"],
            "selected_accounts": list(selected_accounts or []),
            "assigned_accounts": eligible,
            "active_runtimes": [],
            "use_spk": bool(use_spk),
            "hotwords_count": len(hw_words),
            "hotwords": hw_words,
            "pro_auto_stop": bool(pro_auto_stop),
            "keep_free_warm": bool(keep_free_warm),
            "parallel_accounts": bool(parallel_accounts),
            "wait_gpu_enabled": bool(wait_gpu_enabled),
            "wait_gpu_interval_sec": max(0.05, float(wait_gpu_interval_sec or 60.0)),
            "wait_gpu_max_minutes": max(0.01, float(wait_gpu_max_minutes or 30.0)),
            "wait_gpu_fallback_cpu": bool(wait_gpu_fallback_cpu),
            "wait_attempt": 0,
            "wait_elapsed_sec": 0.0,
            "wait_max_sec": round(max(0.01, float(wait_gpu_max_minutes or 30.0)) * 60.0, 1),
            "chunk_mode": "direct",  # Reserved for v2 local FFmpeg long-audio chunking
            "files": clean_files,
            "total_files": len(clean_files),
            "completed_files": 0,
            "total_duration_sec": round(total_dur, 2),
            "results": [],
            "output_dir": str(jdir / "outputs"),
            "logs": [f"{_ts_prefix()} 任务已创建：{len(clean_files)} 个文件，{route['reason']}"],
            "error": "",
            "conflict_412": None,
            "pending_pro_runtime": None,
        }

        ev = threading.Event()
        fb_ev = threading.Event()
        rn_ev = threading.Event()
        with self._lock:
            if check_conflicts:
                active = [j for j in self._jobs.values() if j.get("status") in ACTIVE_JOB_STATUSES]
                if active:
                    active_accs: List[str] = []
                    for j in active:
                        for acc in (j.get("assigned_accounts") or j.get("selected_accounts") or []):
                            if acc and acc not in active_accs:
                                active_accs.append(str(acc))
                    req_accs = list(selected_accounts or []) or eligible
                    overlap = sorted(set(active_accs) & set(req_accs))
                    if overlap:
                        raise JobConflictError(
                            f"当前已有进行中的转写任务占用账号 {', '.join(overlap)}，请等待完成或改选不重叠的账号。"
                        )
                    if not force_parallel:
                        raise JobConflictError(
                            "当前系统中存在进行中的转写任务，如需使用不重叠的账号并行执行，请在二次确认弹窗中确认并行。"
                        )
            (jdir / "outputs").mkdir(parents=True, exist_ok=True)
            self._jobs[job_id] = job
            self._cancel_events[job_id] = ev
            self._fallback_cpu_events[job_id] = fb_ev
            self._retry_now_events[job_id] = rn_ev
            self._save_job_locked(job)

        t = threading.Thread(
            target=self._run_job,
            args=(job_id,),
            name=f"a2t-job-{job_id}",
            daemon=True,
        )
        with self._lock:
            self._threads[job_id] = t
        t.start()
        return json.loads(json.dumps(job))

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") in TERMINAL_JOB_STATUSES:
                return False
            ev = self._cancel_events.get(job_id)
            if ev:
                ev.set()
            job["status"] = "cancelled"
            job["stage_label"] = "正在中止任务..."
            job["logs"].append(f"{_ts_prefix()} 收到取消指令，正在中止转写并清理付费运行时...")
            self._save_job_locked(job)
        return True

    def fallback_job_to_cpu(self, job_id: str) -> bool:
        """Immediately break out of waiting_gpu queue and switch to Free CPU."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") != "waiting_gpu" or job.get("mode") != "free":
                return False
            fb_ev = self._fallback_cpu_events.get(job_id)
            if fb_ev:
                fb_ev.set()
            job["stage_label"] = "正在立即切换至免费 CPU..."
            job["logs"].append(f"{_ts_prefix()} ⚡ 收到指令：不等 GPU 了，立即切换至免费 CPU (asr-cpu-task)！")
            self._save_job_locked(job)
        return True

    def retry_gpu_now(self, job_id: str) -> bool:
        """Wake a waiting_gpu job immediately to probe Colab without waiting out the 60s interval."""
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.get("status") != "waiting_gpu":
                return False
            rn_ev = self._retry_now_events.get(job_id)
            if rn_ev:
                rn_ev.set()
            job["stage_label"] = "收到「立即重问」指令，正在马上再试一次..."
            job["logs"].append(f"{_ts_prefix()} ⚡ 收到指令：跳过当前等待间隔，立即再询问一次 Colab 算力...")
            self._save_job_locked(job)
        return True

    def delete_job(self, job_id: str) -> bool:
        upload_candidates: List[Path] = []
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job.get("status") in ACTIVE_JOB_STATUSES:
                raise ValueError("进行中的任务不可直接删除，请先取消。")
            self._jobs.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._fallback_cpu_events.pop(job_id, None)
            self._retry_now_events.pop(job_id, None)
            self._threads.pop(job_id, None)
            self._shard_progress.pop(job_id, None)
            if self.uploads_dir is not None:
                still_used: set[Path] = set()
                for other in self._jobs.values():
                    for f in (other.get("files") or []):
                        raw = str((f or {}).get("path") or "").strip()
                        if raw:
                            try:
                                still_used.add(Path(raw).resolve())
                            except OSError:
                                continue
                for f in (job.get("files") or []):
                    raw = str((f or {}).get("path") or "").strip()
                    if not raw:
                        continue
                    try:
                        p = Path(raw).resolve()
                        if p.is_relative_to(self.uploads_dir) and p not in still_used:
                            upload_candidates.append(p)
                    except OSError:
                        continue
        jdir = self._job_dir(job_id)
        if jdir.is_dir():
            shutil.rmtree(jdir, ignore_errors=True)
        for up in upload_candidates:
            try:
                if up.is_file():
                    up.unlink(missing_ok=True)
                parent = up.parent
                if self.uploads_dir is not None and parent != self.uploads_dir and parent.is_relative_to(self.uploads_dir):
                    if parent.is_dir() and not any(parent.iterdir()):
                        parent.rmdir()
            except OSError:
                continue
        return True

    def shutdown(self) -> None:
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
            timers = list(self._idle_stop_timers.values())
            self._idle_stop_timers.clear()
            threads = list(self._threads.values())
        for tm in timers:
            try:
                tm.cancel()
            except Exception:
                pass
        for t in threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2.0)

    def _schedule_pro_idle_stop(self, account: str, session_name: str, job_id: str) -> None:
        key = (account, session_name)
        with self._lock:
            old = self._idle_stop_timers.pop(key, None)
            if old:
                old.cancel()
            delay = self.pro_post_idle_stop_sec
            if delay <= 0:
                return

            def _do_stop() -> None:
                try:
                    self.adapter.stop_runtime(account=account, session_name=session_name)
                    self._append_log(job_id, f"⏱️ Pro 宽限期已到，已自动释放 {account}/{session_name} 停止计费。")
                except Exception as exc:
                    self._append_log(job_id, f"⚠️ 自动释放 Pro 运行时 {account}/{session_name} 失败：{exc}")
                finally:
                    with self._lock:
                        self._idle_stop_timers.pop(key, None)

            tm = threading.Timer(delay, _do_stop)
            tm.daemon = True
            self._idle_stop_timers[key] = tm
            tm.start()

    def _cancel_pro_idle_stop(self, account: str, session_name: str) -> None:
        key = (account, session_name)
        with self._lock:
            tm = self._idle_stop_timers.pop(key, None)
            if tm:
                tm.cancel()

    def _provision_account_runtime(
        self,
        *,
        job_id: str,
        candidate_accounts: Sequence[str],
        fallback_chain: Sequence[Optional[str]],
        session_name: str,
        cancel_ev: threading.Event,
        fallback_cpu_ev: Optional[threading.Event] = None,
        mode: str = "free",
        wait_gpu_enabled: bool = True,
        wait_gpu_interval_sec: float = 60.0,
        wait_gpu_max_minutes: float = 30.0,
        wait_gpu_fallback_cpu: bool = True,
    ) -> Tuple[str, Optional[str], str]:
        """Try candidate accounts & hardware fallback chain with optional low-frequency GPU sniping queue."""
        gpu_targets = [h for h in fallback_chain if h is not None]
        allow_cpu = any(h is None for h in fallback_chain)
        last_err = "未能分配到可用 Colab 运行时"
        hard_failed_accounts: set[str] = set()

        retry_now_ev = self._retry_now_events.get(job_id)
        probe_fn = getattr(self.adapter, "probe_account_eligibility", None)
        adopt_fn = getattr(self.adapter, "adopt_runtime", None)

        def _try_once(hw: Optional[str], sess: str) -> Tuple[Optional[Tuple[str, Optional[str], str]], bool, str]:
            hw_label = hw or "CPU"
            saw_retryable = False
            local_err = last_err
            for acc in candidate_accounts:
                if acc in hard_failed_accounts:
                    continue
                if cancel_ev.is_set():
                    raise RuntimeError("任务已取消")
                if fallback_cpu_ev and fallback_cpu_ev.is_set() and hw is not None:
                    return None, False, "用户手动切换免费 CPU"
                self._cancel_pro_idle_stop(acc, sess)

                # Pre-flight eligibility probe & adopt existing runtime before creating a new one
                if hw is not None and callable(probe_fn):
                    try:
                        probe = probe_fn(acc, gpu=hw)
                    except Exception:
                        probe = None
                    if isinstance(probe, dict) and probe.get("ok"):
                        if probe.get("gpu_eligible") is False:
                            self._append_log(job_id, f"⏭️ 账号 [{acc}] 当前无 {hw_label} 资格（ccu-info 预检），跳过。")
                            local_err = f"{acc} ({hw_label}): 账号当前无 {hw_label} 资格"
                            continue
                        if int(probe.get("assignments_count") or 0) > 0 and callable(adopt_fn):
                            try:
                                adopted = adopt_fn(account=acc, session_name=sess, gpu=hw)
                            except Exception:
                                adopted = None
                            if isinstance(adopted, dict) and adopted.get("adopted"):
                                actual_hw = adopted.get("hardware") or adopted.get("gpu") or hw
                                actual_label = str(actual_hw or "CPU").upper()
                                adopted_sess = str(adopted.get("session_name") or sess).strip() or sess
                                norm_gpu = None if actual_label in {"", "CPU", "NONE"} else actual_label
                                self._append_log(job_id, f"♻️ 已自动领养账号 [{acc}] 现有 {actual_label} 运行时（{adopted_sess}），免排队不撞 412。")
                                return (acc, norm_gpu, adopted_sess), False, ""

                self._append_log(job_id, f"🔌 正在为账号 [{acc}] 分配 {hw_label} 运行时（会话 {sess}）...")
                if mode == "pro":
                    self._update_job(job_id, pending_pro_runtime={"account": acc, "session_name": sess, "hardware": hw_label})
                try:
                    res = self.adapter.create_runtime(
                        account=acc,
                        session_name=sess,
                        gpu=hw,
                        high_mem=False,
                    )
                    if mode == "pro":
                        self._update_job(job_id, pending_pro_runtime=None)
                    if isinstance(res, dict) and res.get("ok") is False:
                        raise BridgeAdapterError(str(res.get("error") or "create_runtime failed"))
                    actual_gpu = res.get("gpu") if isinstance(res, dict) else hw
                    actual_label = str(actual_gpu or "CPU").upper()
                    reused = bool(isinstance(res, dict) and res.get("reused"))
                    self._append_log(
                        job_id,
                        f"✅ 账号 [{acc}] {actual_label} 运行时已就绪{'（复用热机）' if reused else ''}。",
                    )
                    return (acc, (str(actual_gpu).upper() if actual_gpu else None), sess), False, ""
                except Exception as exc:
                    if mode == "pro":
                        self._update_job(job_id, pending_pro_runtime=None)
                    err_str = str(exc)
                    if hw is not None and callable(adopt_fn) and any(
                        tok in err_str.lower() for tok in ("timeout", "timed out", "502", "503", "504")
                    ):
                        try:
                            adopted = adopt_fn(account=acc, session_name=sess, gpu=hw)
                        except Exception:
                            adopted = None
                        if isinstance(adopted, dict) and adopted.get("adopted"):
                            actual_hw = adopted.get("hardware") or adopted.get("gpu") or hw
                            actual_label = str(actual_hw or "CPU").upper()
                            adopted_sess = str(adopted.get("session_name") or sess).strip() or sess
                            norm_gpu = None if actual_label in {"", "CPU", "NONE"} else actual_label
                            self._append_log(job_id, f"♻️ 分配请求超时后已成功领养账号 [{acc}] 云端实例（{adopted_sess}）。")
                            return (acc, norm_gpu, adopted_sess), False, ""
                    err_kind, zh_hint = _classify_gpu_provision_error(err_str, getattr(exc, "code", ""))
                    if err_kind == "out_of_stock":
                        local_err = f"{acc} ({hw_label}): {exc}"
                        saw_retryable = True
                        self._append_log(job_id, f"⚠️ 账号 [{acc}] {hw_label} 暂时无空闲算力（{exc}）")
                        continue
                    if err_kind in {"too_many_runtimes", "auth"}:
                        hard_failed_accounts.add(acc)
                    if err_kind == "too_many_runtimes":
                        self._update_job(
                            job_id,
                            conflict_412={
                                "account": acc,
                                "hardware": hw_label,
                                "colab_url": "https://colab.research.google.com/",
                                "message": zh_hint,
                            },
                        )
                    if zh_hint:
                        local_err = f"{acc} ({hw_label}): {zh_hint}（原始信息：{exc}）"
                        self._append_log(job_id, f"❌ 账号 [{acc}] {hw_label} 快速中止（不盲等）：{zh_hint}")
                    else:
                        local_err = f"{acc} ({hw_label}): {exc}"
                        self._append_log(job_id, f"❌ 账号 [{acc}] {hw_label} 分配失败：{exc}")
            return None, saw_retryable, local_err

        # Phase 1: Try GPU targets (with optional low-frequency waiting_gpu queue on 503/capacity)
        if gpu_targets:
            primary_label = gpu_targets[0]
            max_wait_sec = max(0.5, float(wait_gpu_max_minutes or 30.0) * 60.0)
            interval_sec = max(0.05, float(wait_gpu_interval_sec or 60.0))
            wait_started = time.monotonic()
            attempt = 0

            while True:
                attempt += 1
                any_retryable = False
                for hw in gpu_targets:
                    got, retryable, err_txt = _try_once(hw, session_name)
                    if got is not None:
                        return got
                    if err_txt:
                        last_err = err_txt
                    any_retryable = any_retryable or retryable
                    if fallback_cpu_ev and fallback_cpu_ev.is_set():
                        break

                if cancel_ev.is_set():
                    raise RuntimeError("任务已取消")
                if fallback_cpu_ev and fallback_cpu_ev.is_set():
                    break
                if (not wait_gpu_enabled) or (not any_retryable):
                    break

                elapsed = time.monotonic() - wait_started
                if elapsed >= max_wait_sec:
                    self._append_log(
                        job_id,
                        f"⏱️ 排队等待 {primary_label} 已达上限（{wait_gpu_max_minutes:g} 分钟），共尝试 {attempt} 次仍无空闲卡。",
                    )
                    break

                elapsed_min = elapsed / 60.0
                stage_msg = (
                    f"没有空闲的 {primary_label}，正在低频排队（第 {attempt} 次询问 · "
                    f"已等 {elapsed_min:.1f}/{wait_gpu_max_minutes:g} 分钟，不耗算力）"
                )
                self._update_job(
                    job_id,
                    status="waiting_gpu",
                    stage_label=stage_msg,
                    wait_attempt=attempt,
                    wait_elapsed_sec=round(elapsed, 1),
                    wait_max_sec=round(max_wait_sec, 1),
                )
                if attempt == 1:
                    self._append_log(
                        job_id,
                        f"🕒 没有空闲的 {primary_label}，已进入后台低频排队（约每 {interval_sec:g}s 询问一次，上限 {wait_gpu_max_minutes:g} 分钟，等待期间不分配机器不烧算力；可随时取消或切换 CPU）。",
                    )

                # Interruptible sleep so cancel, retry-now, or fallback-cpu responds immediately
                sleep_deadline = min(time.monotonic() + interval_sec, wait_started + max_wait_sec)
                while time.monotonic() < sleep_deadline:
                    if cancel_ev.is_set():
                        raise RuntimeError("任务已取消")
                    if fallback_cpu_ev and fallback_cpu_ev.is_set():
                        break
                    if retry_now_ev and retry_now_ev.is_set():
                        retry_now_ev.clear()
                        break
                    step = min(0.25, max(0.01, sleep_deadline - time.monotonic()))
                    time.sleep(step)
                if fallback_cpu_ev and fallback_cpu_ev.is_set():
                    break

        # Phase 2: CPU execution (either directly requested, user clicked fallback-cpu, or Free timeout auto-fallback)
        user_forced_cpu = bool(fallback_cpu_ev and fallback_cpu_ev.is_set() and mode == "free")
        if allow_cpu and (not gpu_targets or user_forced_cpu or (mode == "free" and wait_gpu_fallback_cpu)):
            cpu_sess = session_name if session_name.startswith("asr-cpu-task") else "asr-cpu-task"
            if gpu_targets:
                self._update_job(job_id, status="provisioning", stage_label="正在切换至免费 CPU 运行时...")
                self._append_log(job_id, "🔄 切换至免费 CPU (asr-cpu-task) 继续执行转写...")
            got, _, err_txt = _try_once(None, cpu_sess)
            if got is not None:
                return got
            if err_txt:
                last_err = err_txt

        raise RuntimeError(last_err)

    def _run_shard_worker(
        self,
        *,
        job_id: str,
        shard_idx: int,
        total_shards: int = 1,
        shard_files: Sequence[Dict[str, Any]],
        candidate_accounts: Sequence[str],
        fallback_chain: Sequence[Optional[str]],
        mode: str,
        use_spk: bool,
        hotwords: Sequence[str],
        pro_auto_stop: bool,
        keep_free_warm: bool,
        funasr_script: Path,
        cancel_ev: threading.Event,
        fallback_cpu_ev: Optional[threading.Event] = None,
        wait_gpu_enabled: bool = True,
        wait_gpu_interval_sec: float = 60.0,
        wait_gpu_max_minutes: float = 30.0,
        wait_gpu_fallback_cpu: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run one shard of files on one allocated Colab runtime and download transcripts."""
        base_sess = "asr-cpu-task" if (fallback_chain and fallback_chain[0] is None) else self.default_session_name
        session_name = base_sess if shard_idx == 0 else f"{base_sess}-{shard_idx + 1}"

        account, active_gpu, session_name = self._provision_account_runtime(
            job_id=job_id,
            candidate_accounts=candidate_accounts,
            fallback_chain=fallback_chain,
            session_name=session_name,
            cancel_ev=cancel_ev,
            fallback_cpu_ev=fallback_cpu_ev,
            mode=mode,
            wait_gpu_enabled=wait_gpu_enabled,
            wait_gpu_interval_sec=wait_gpu_interval_sec,
            wait_gpu_max_minutes=wait_gpu_max_minutes,
            wait_gpu_fallback_cpu=wait_gpu_fallback_cpu,
        )
        hw_label = active_gpu or "CPU"
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                rts = job.setdefault("active_runtimes", [])
                rts.append({"account": account, "session_name": session_name, "hardware": hw_label})
                self._save_job_locked(job)

        jdir = self._job_dir(job_id)
        out_dir = jdir / "outputs"
        remote_root = f"/content/a2t_studio/{job_id}_s{shard_idx}"
        remote_in_dir = f"{remote_root}/in"
        remote_out_dir = f"{remote_root}/out"
        remote_script = "/content/funasr_transcribe.py"
        worker_succeeded = False

        try:
            self._update_job(job_id, status="uploading", stage_label=f"上传音频与引擎至 [{account}] ({hw_label})...")
            self.adapter.upload_file(
                account=account,
                session_name=session_name,
                local_path=str(funasr_script),
                remote_path=remote_script,
            )

            # Single file uploads directly; multiple files pack into a single .zip for 1-RTT upload
            if len(shard_files) == 1:
                src_p = Path(str(shard_files[0]["path"]))
                remote_input = f"{remote_in_dir}/{_safe_filename(src_p.name)}"
                self._append_log(job_id, f"📤 上传文件 [{src_p.name}] -> {account}:{remote_input}")
                self.adapter.upload_file(
                    account=account,
                    session_name=session_name,
                    local_path=str(src_p),
                    remote_path=remote_input,
                )
            else:
                bundle_zip = jdir / f"bundle_s{shard_idx}.zip"
                with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                    seen_names: set[str] = set()
                    for idx, item in enumerate(shard_files):
                        src_p = Path(str(item["path"]))
                        arc = _safe_filename(src_p.name)
                        if arc in seen_names:
                            arc = f"{idx:02d}_{arc}"
                        seen_names.add(arc)
                        zf.write(src_p, arcname=arc)
                remote_input = f"{remote_in_dir}/inputs.zip"
                self._append_log(job_id, f"📦 已打包 {len(shard_files)} 个文件为 inputs.zip，正在上传至 [{account}]...")
                self.adapter.upload_file(
                    account=account,
                    session_name=session_name,
                    local_path=str(bundle_zip),
                    remote_path=remote_input,
                )
                try:
                    bundle_zip.unlink(missing_ok=True)
                except OSError:
                    pass

            if cancel_ev.is_set():
                raise RuntimeError("任务已取消")

            self._update_job(job_id, status="transcribing", stage_label=f"云端 FunASR 转写中 ({account} · {hw_label})...")
            hotwords_str = " ".join(hotwords)
            start_code = (
                "import os, subprocess, sys\n"
                f"os.makedirs({remote_out_dir!r}, exist_ok=True)\n"
                "env = dict(os.environ)\n"
                "env['ASR_MODE'] = 'transcribe_start'\n"
                f"env['ASR_INPUT'] = {remote_input!r}\n"
                f"env['ASR_OUT_DIR'] = {remote_out_dir!r}\n"
                f"env['ASR_USE_SPK'] = {'1' if use_spk else '0'!r}\n"
                f"env['ASR_HOTWORDS'] = {hotwords_str!r}\n"
                "env['ASR_AUTO_INSTALL'] = '1'\n"
                f"p = subprocess.run([sys.executable, {remote_script!r}], env=env, capture_output=True, text=True)\n"
                "print(p.stdout)\n"
                "if p.returncode != 0:\n"
                "    print(p.stderr, file=sys.stderr)\n"
                "    raise SystemExit(p.returncode)\n"
            )
            start_res = self.adapter.exec_code(
                account=account,
                session_name=session_name,
                code=start_code,
                timeout_sec=180.0,
                auto_create=False,
            )
            if isinstance(start_res, dict) and start_res.get("ok") is False:
                raise RuntimeError(f"云端启动转写失败: {start_res.get('error') or start_res.get('stderr')}")
            self._append_log(job_id, f"🚀 云端后台转写进程已启动（{account} · {hw_label}），开始实时观测进度与 ETA...")

            # Poll transcribe_status until done / failed / cancelled
            status_code = (
                "import json, os, subprocess, sys\n"
                "env = dict(os.environ)\n"
                "env['ASR_MODE'] = 'transcribe_status'\n"
                f"env['ASR_OUT_DIR'] = {remote_out_dir!r}\n"
                f"p = subprocess.run([sys.executable, {remote_script!r}], env=env, capture_output=True, text=True)\n"
                "print(p.stdout.strip())\n"
            )
            last_stage_msg = ""
            while True:
                if cancel_ev.is_set():
                    raise RuntimeError("任务已取消")
                time.sleep(self.poll_interval_sec)
                if cancel_ev.is_set():
                    raise RuntimeError("任务已取消")

                st_res = self.adapter.exec_code(
                    account=account,
                    session_name=session_name,
                    code=status_code,
                    timeout_sec=60.0,
                    auto_create=False,
                )
                stdout = str((st_res or {}).get("stdout") or "").strip()
                payload: Dict[str, Any] = {}
                for line in reversed(stdout.splitlines()):
                    s = line.strip()
                    if s.startswith("{") and s.endswith("}"):
                        try:
                            payload = json.loads(s)
                            break
                        except Exception:
                            continue

                st = str(payload.get("status") or "").lower()
                stage = str(payload.get("stage") or st or "running")
                eta = payload.get("eta_sec")
                comp = int(payload.get("completed_files") or 0)
                tot = max(1, int(payload.get("total_files") or len(shard_files)))
                curr = str(payload.get("current_file") or "")
                pct = min(96.0, round((comp / tot) * 85.0 + 10.0, 1)) if tot > 0 else 15.0

                label = f"[{account} · {hw_label}] {stage}"
                if curr:
                    label += f" · {curr}"
                if eta is not None:
                    try:
                        label += f" (剩余约 {int(float(eta))}s)"
                    except (TypeError, ValueError):
                        pass

                self._update_shard_progress(
                    job_id,
                    shard_idx,
                    pct,
                    total_shards=total_shards,
                    stage_label=label,
                    eta_sec=float(eta) if eta is not None else None,
                )
                if label != last_stage_msg:
                    self._append_log(job_id, f"📊 {label}")
                    last_stage_msg = label

                if st in {"done", "completed"}:
                    break
                if st in {"failed", "error"}:
                    tail = payload.get("tail") or []
                    detail = str(payload.get("error") or (tail[-1] if tail else "云端转写异常退出"))
                    raise RuntimeError(detail)

            # Collect remote transcript.json files via a lightweight summary command
            self._update_job(job_id, status="downloading", stage_label=f"正在拉取 [{account}] 转写产物...")
            collect_code = (
                "import json, pathlib\n"
                f"root = pathlib.Path({remote_out_dir!r})\n"
                "items = []\n"
                "for jf in sorted(root.rglob('transcript.json')):\n"
                "    items.append({'rel': str(jf.relative_to(root)), 'abs': str(jf), 'stem': jf.parent.name})\n"
                "print(json.dumps(items, ensure_ascii=False))\n"
            )
            col_res = self.adapter.exec_code(
                account=account,
                session_name=session_name,
                code=collect_code,
                timeout_sec=60.0,
                auto_create=False,
            )
            col_out = str((col_res or {}).get("stdout") or "").strip()
            remote_items: List[Dict[str, Any]] = []
            for line in reversed(col_out.splitlines()):
                s = line.strip()
                if s.startswith("[") and s.endswith("]"):
                    try:
                        remote_items = json.loads(s)
                        break
                    except Exception:
                        continue

            shard_results: List[Dict[str, Any]] = []
            src_by_stem = {Path(str(f["path"])).stem: f for f in shard_files}
            for r_idx, r_item in enumerate(remote_items):
                stem = _safe_filename(str(r_item.get("stem") or f"item_{r_idx}"))
                local_item_dir = out_dir / f"s{shard_idx}_{stem}"
                local_item_dir.mkdir(parents=True, exist_ok=True)
                local_json = local_item_dir / "transcript.json"
                self.adapter.download_file(
                    account=account,
                    session_name=session_name,
                    remote_path=str(r_item["abs"]),
                    local_path=str(local_json),
                )
                tdata = safe_read_json(local_json) or {}
                matched_src = src_by_stem.get(stem) or (shard_files[0] if len(shard_files) == 1 else {})
                segments = tdata.get("segments") if isinstance(tdata.get("segments"), list) else []
                speakers = sorted({str(s.get("speaker") or "").strip() for s in segments if isinstance(s, dict) and s.get("speaker")})
                # Pre-materialize default TXT & SRT locally
                for ext_fmt in ("txt", "srt"):
                    txt_content, _, ext = render_export_content(
                        fmt=ext_fmt,
                        title=str(matched_src.get("name") or stem),
                        segments=segments,
                        full_text=str(tdata.get("text") or tdata.get("full_text") or ""),
                        metadata={"duration_sec": tdata.get("duration_sec") or matched_src.get("duration_sec"), "hardware": hw_label},
                    )
                    (local_item_dir / f"{stem}{ext}").write_text(txt_content, encoding="utf-8")

                file_key = f"s{shard_idx}_{stem}"
                shard_results.append({
                    "file_key": file_key,
                    "title": str(matched_src.get("name") or stem),
                    "source_path": str(matched_src.get("path") or ""),
                    "source_index": matched_src.get("index"),
                    "is_video": bool(matched_src.get("is_video", False)),
                    "account": account,
                    "hardware": hw_label,
                    "duration_sec": float(tdata.get("duration_sec") or matched_src.get("duration_sec") or 0.0),
                    "segment_count": len(segments),
                    "speakers": speakers,
                    "transcript_json": str(local_json),
                    "output_dir": str(local_item_dir),
                })

            worker_succeeded = True
            self._update_shard_progress(job_id, shard_idx, 100.0, total_shards=total_shards)
            self._append_log(job_id, f"🎉 账号 [{account}] ({hw_label}) 完成 {len(shard_results)} 个文件转写并已落盘。")
            return shard_results
        finally:
            # Strict cost protection for Pro mode; optional warm keep for Free mode
            if mode == "pro":
                if pro_auto_stop or (not worker_succeeded) or cancel_ev.is_set():
                    try:
                        self.adapter.stop_runtime(account=account, session_name=session_name)
                        self._append_log(job_id, f"🛑 已立即释放 Pro 运行时 {account}/{session_name} 停止计费。")
                    except Exception as exc:
                        self._append_log(job_id, f"⚠️ 释放 Pro 运行时 {account}/{session_name} 失败：{exc}")
                else:
                    self._append_log(
                        job_id,
                        f"⏳ Pro 运行时 {account}/{session_name} 进入 {int(self.pro_post_idle_stop_sec)}s 热机宽限期，到期自动停机。",
                    )
                    self._schedule_pro_idle_stop(account, session_name, job_id)
            elif not keep_free_warm:
                try:
                    self.adapter.stop_runtime(account=account, session_name=session_name)
                    self._append_log(job_id, f"🛑 已按配置释放免费运行时 {account}/{session_name}。")
                except Exception:
                    pass

    def _run_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if not job:
            return
        with self._lock:
            cancel_ev = self._cancel_events.get(job_id) or threading.Event()
            fallback_cpu_ev = self._fallback_cpu_events.get(job_id) or threading.Event()

        try:
            funasr_script = self.engine.resolve_funasr_script()
            if not funasr_script:
                raise RuntimeError("未找到 funasr_transcribe.py 引擎脚本，请确认 colab-bridge 或 vendor 目录完整。")

            self._update_job(job_id, status="provisioning", stage_label="正在调度 Colab 算力...", progress_pct=5.0)
            files = list(job.get("files") or [])
            accounts = list(job.get("assigned_accounts") or [])
            fallback_chain = list(job.get("fallback_chain") or [None])
            mode = str(job.get("mode") or "free")
            use_spk = bool(job.get("use_spk", True))
            hotwords = list(job.get("hotwords") or [])
            pro_auto_stop = bool(job.get("pro_auto_stop", True))
            keep_free_warm = bool(job.get("keep_free_warm", True))
            parallel_accounts = bool(job.get("parallel_accounts", True))
            wait_gpu_enabled = bool(job.get("wait_gpu_enabled", True))
            wait_gpu_interval_sec = float(job.get("wait_gpu_interval_sec", 60.0))
            wait_gpu_max_minutes = float(job.get("wait_gpu_max_minutes", 30.0))
            wait_gpu_fallback_cpu = bool(job.get("wait_gpu_fallback_cpu", True))

            use_parallel = parallel_accounts and len(files) > 1 and len(accounts) > 1
            all_results: List[Dict[str, Any]] = []

            if use_parallel:
                shards = _balance_files_across_workers(files, len(accounts))
                total_shards = len(shards)
                shard_errors: List[str] = []
                self._append_log(job_id, f"⚡ 多号并行分片：{len(files)} 个文件均衡分配至 {total_shards} 个账号并发转写。")
                with ThreadPoolExecutor(max_workers=total_shards) as pool:
                    futures = {}
                    for s_idx, s_files in enumerate(shards):
                        # Put assigned account first, keep others as failover tail
                        ordered_accs = [accounts[s_idx]] + [a for i, a in enumerate(accounts) if i != s_idx]
                        fut = pool.submit(
                            self._run_shard_worker,
                            job_id=job_id,
                            shard_idx=s_idx,
                            total_shards=total_shards,
                            shard_files=s_files,
                            candidate_accounts=ordered_accs,
                            fallback_chain=fallback_chain,
                            mode=mode,
                            use_spk=use_spk,
                            hotwords=hotwords,
                            pro_auto_stop=pro_auto_stop,
                            keep_free_warm=keep_free_warm,
                            funasr_script=funasr_script,
                            cancel_ev=cancel_ev,
                            fallback_cpu_ev=fallback_cpu_ev,
                            wait_gpu_enabled=wait_gpu_enabled,
                            wait_gpu_interval_sec=wait_gpu_interval_sec,
                            wait_gpu_max_minutes=wait_gpu_max_minutes,
                            wait_gpu_fallback_cpu=wait_gpu_fallback_cpu,
                        )
                        futures[fut] = s_idx
                    for fut in as_completed(futures):
                        s_idx = futures[fut]
                        try:
                            res_list = fut.result()
                            all_results.extend(res_list)
                            self._update_job(job_id, completed_files=len(all_results), results=list(all_results))
                        except Exception as shard_exc:
                            if cancel_ev.is_set():
                                raise
                            err_msg = f"分片 #{s_idx + 1} 失败：{shard_exc}"
                            shard_errors.append(err_msg)
                            self._append_log(job_id, f"⚠️ {err_msg}（已保留其它分片成果）")
                if shard_errors and not all_results:
                    raise RuntimeError("；".join(shard_errors))
                if shard_errors and all_results and not cancel_ev.is_set():
                    summary_err = "；".join(shard_errors)
                    self._append_log(job_id, f"⚠️ 任务部分完成：已保存 {len(all_results)} 份成功文稿；{summary_err}")
                    self._update_job(
                        job_id,
                        status="completed",
                        stage_label=f"部分完成（成功 {len(all_results)}/{len(files)} 个文件）",
                        progress_pct=100.0,
                        eta_sec=0.0,
                        completed_files=len(all_results),
                        results=all_results,
                        error=summary_err,
                        finished_at=_now_iso(),
                    )
                    return
            else:
                all_results = self._run_shard_worker(
                    job_id=job_id,
                    shard_idx=0,
                    shard_files=files,
                    candidate_accounts=accounts,
                    fallback_chain=fallback_chain,
                    mode=mode,
                    use_spk=use_spk,
                    hotwords=hotwords,
                    pro_auto_stop=pro_auto_stop,
                    keep_free_warm=keep_free_warm,
                    funasr_script=funasr_script,
                    cancel_ev=cancel_ev,
                    fallback_cpu_ev=fallback_cpu_ev,
                    wait_gpu_enabled=wait_gpu_enabled,
                    wait_gpu_interval_sec=wait_gpu_interval_sec,
                    wait_gpu_max_minutes=wait_gpu_max_minutes,
                    wait_gpu_fallback_cpu=wait_gpu_fallback_cpu,
                )

            if cancel_ev.is_set():
                self._update_job(job_id, status="cancelled", stage_label="任务已取消", finished_at=_now_iso())
                return

            self._append_log(job_id, f"✅ 任务圆满完成！共输出 {len(all_results)} 份转写文稿，可在审校台点击时间戳回听并导出。")
            self._update_job(
                job_id,
                status="completed",
                stage_label="全部转写完成",
                progress_pct=100.0,
                eta_sec=0.0,
                completed_files=len(all_results),
                results=all_results,
                finished_at=_now_iso(),
            )
        except Exception as exc:
            if cancel_ev.is_set():
                self._update_job(job_id, status="cancelled", stage_label="任务已取消", finished_at=_now_iso())
            else:
                self._append_log(job_id, f"❌ 任务执行失败：{exc}")
                self._update_job(
                    job_id,
                    status="failed",
                    stage_label="转写失败",
                    error=str(exc),
                    finished_at=_now_iso(),
                )

    def get_job_review_payload(self, job_id: str) -> Dict[str, Any]:
        """Load full transcript segments + saved review overrides (speaker_map, text_overrides) for UI."""
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"任务不存在: {job_id}")
        review = safe_read_json(self._review_file(job_id))
        if not isinstance(review, dict):
            review = {}
        files_review = review.get("files") if isinstance(review.get("files"), dict) else {}

        items: List[Dict[str, Any]] = []
        for idx, res in enumerate(job.get("results") or []):
            file_key = str(res.get("file_key") or f"item_{idx}")
            tdata = safe_read_json(Path(str(res.get("transcript_json") or ""))) or {}
            segments = tdata.get("segments") if isinstance(tdata.get("segments"), list) else []
            f_rev = files_review.get(file_key) if isinstance(files_review.get(file_key), dict) else {}
            speaker_map = f_rev.get("speaker_map") if isinstance(f_rev.get("speaker_map"), dict) else {}
            text_overrides = f_rev.get("text_overrides") if isinstance(f_rev.get("text_overrides"), dict) else {}
            speakers = sorted({str(s.get("speaker") or "").strip() for s in segments if isinstance(s, dict) and s.get("speaker")})
            src_path = str(res.get("source_path") or "")
            items.append({
                "file_key": file_key,
                "title": str(res.get("title") or file_key),
                "has_media": bool(src_path and Path(src_path).is_file()),
                "is_video": bool(res.get("is_video", False)),
                "media_url": f"/api/a2t/jobs/{job_id}/media/{file_key}" if (src_path and Path(src_path).is_file()) else "",
                "duration_sec": float(res.get("duration_sec") or 0.0),
                "hardware": str(res.get("hardware") or ""),
                "account": str(res.get("account") or ""),
                "speakers": speakers,
                "speaker_map": speaker_map,
                "text_overrides": text_overrides,
                "full_text": str(tdata.get("text") or tdata.get("full_text") or ""),
                "segments": segments,
            })
        return {"ok": True, "job_id": job_id, "items": items}

    def save_job_review(
        self,
        job_id: str,
        *,
        file_key: str,
        speaker_map: Optional[Dict[str, str]] = None,
        text_overrides: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"任务不存在: {job_id}")
        rf = self._review_file(job_id)
        with self._lock:
            existing = safe_read_json(rf)
            data = dict(existing) if isinstance(existing, dict) else {}
            files_map = data.get("files") if isinstance(data.get("files"), dict) else {}
            cur = dict(files_map.get(file_key) or {}) if isinstance(files_map.get(file_key), dict) else {}
            if speaker_map is not None:
                cur["speaker_map"] = {str(k): str(v).strip() for k, v in speaker_map.items() if str(k).strip()}
            if text_overrides is not None:
                cur["text_overrides"] = {str(k): str(v) for k, v in text_overrides.items()}
            cur["updated_at"] = _now_iso()
            files_map[file_key] = cur
            data["files"] = files_map
            atomic_write_json(rf, data)

        # Also refresh exported TXT/SRT on disk so local folder stays in sync
        for res in (job.get("results") or []):
            if str(res.get("file_key")) == file_key:
                tdata = safe_read_json(Path(str(res.get("transcript_json") or ""))) or {}
                out_dir = Path(str(res.get("output_dir") or ""))
                if out_dir.is_dir():
                    stem = Path(str(res.get("title") or file_key)).stem
                    for fmt in ("txt", "srt"):
                        content, _, ext = render_export_content(
                            fmt=fmt,
                            title=str(res.get("title") or file_key),
                            segments=tdata.get("segments") or [],
                            full_text=str(tdata.get("text") or ""),
                            speaker_map=cur.get("speaker_map"),
                            text_overrides=cur.get("text_overrides"),
                            metadata={"duration_sec": res.get("duration_sec"), "hardware": res.get("hardware")},
                        )
                        (out_dir / f"{_safe_filename(stem)}{ext}").write_text(content, encoding="utf-8")
                break
        return {"ok": True, "file_key": file_key, "saved": cur}

    def export_job_file(self, job_id: str, file_key: str, fmt: str) -> Tuple[str, str, str]:
        """Return (content, media_type, download_filename)."""
        payload = self.get_job_review_payload(job_id)
        for item in payload["items"]:
            if item["file_key"] == file_key:
                content, media_type, ext = render_export_content(
                    fmt=fmt,
                    title=item["title"],
                    segments=item["segments"],
                    full_text=item["full_text"],
                    speaker_map=item["speaker_map"],
                    text_overrides=item["text_overrides"],
                    metadata={"duration_sec": item["duration_sec"], "hardware": item["hardware"]},
                )
                stem = _safe_filename(Path(item["title"]).stem or file_key)
                return content, media_type, f"{stem}{ext}"
        raise KeyError(f"未找到转写结果: {file_key}")

    def resolve_media_path(self, job_id: str, file_key: str) -> Path:
        job = self.get_job(job_id)
        if not job:
            raise KeyError(f"任务不存在: {job_id}")
        for res in (job.get("results") or []):
            if str(res.get("file_key")) == file_key:
                p = Path(str(res.get("source_path") or "")).resolve()
                if p.is_file():
                    return p
        raise FileNotFoundError(f"原始音视频文件不存在: {file_key}")
