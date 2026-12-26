"""Colab runtime provisioning, eligibility probing, adoption, and low-frequency GPU sniping queue."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, Sequence, Tuple

try:
    from ...core.bridge_adapter import BridgeAdapterError
except (ImportError, ValueError):
    from core.bridge_adapter import BridgeAdapterError  # type: ignore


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


def provision_account_runtime(
    *,
    adapter: Any,
    job_id: str,
    candidate_accounts: Sequence[str],
    fallback_chain: Sequence[Optional[str]],
    session_name: str,
    cancel_ev: threading.Event,
    fallback_cpu_ev: Optional[threading.Event] = None,
    retry_now_ev: Optional[threading.Event] = None,
    mode: str = "free",
    wait_gpu_enabled: bool = True,
    wait_gpu_interval_sec: float = 60.0,
    wait_gpu_max_minutes: float = 30.0,
    wait_gpu_fallback_cpu: bool = True,
    log_cb: Callable[[str, str], None],
    update_job_cb: Callable[..., None],
    cancel_pro_idle_stop_cb: Callable[[str, str], None],
) -> Tuple[str, Optional[str], str]:
    """Try candidate accounts & hardware fallback chain with optional low-frequency GPU sniping queue."""
    gpu_targets = [h for h in fallback_chain if h is not None]
    allow_cpu = any(h is None for h in fallback_chain)
    last_err = "未能分配到可用 Colab 运行时"
    hard_failed_accounts: set[str] = set()

    probe_fn = getattr(adapter, "probe_account_eligibility", None)
    adopt_fn = getattr(adapter, "adopt_runtime", None)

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
            cancel_pro_idle_stop_cb(acc, sess)

            # Pre-flight eligibility probe & adopt existing runtime before creating a new one
            if hw is not None and callable(probe_fn):
                try:
                    probe = probe_fn(acc, gpu=hw)
                except Exception:
                    probe = None
                if isinstance(probe, dict) and probe.get("ok"):
                    if probe.get("gpu_eligible") is False:
                        log_cb(job_id, f"⏭️ 账号 [{acc}] 当前无 {hw_label} 资格（ccu-info 预检），跳过。")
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
                            log_cb(job_id, f"♻️ 已自动领养账号 [{acc}] 现有 {actual_label} 运行时（{adopted_sess}），免排队不撞 412。")
                            return (acc, norm_gpu, adopted_sess), False, ""

            log_cb(job_id, f"🔌 正在为账号 [{acc}] 分配 {hw_label} 运行时（会话 {sess}）...")
            if mode == "pro":
                update_job_cb(job_id, pending_pro_runtime={"account": acc, "session_name": sess, "hardware": hw_label})
            try:
                res = adapter.create_runtime(
                    account=acc,
                    session_name=sess,
                    gpu=hw,
                    high_mem=False,
                )
                if mode == "pro":
                    update_job_cb(job_id, pending_pro_runtime=None)
                if isinstance(res, dict) and res.get("ok") is False:
                    raise BridgeAdapterError(str(res.get("error") or "create_runtime failed"))
                actual_gpu = res.get("gpu") if isinstance(res, dict) else hw
                actual_label = str(actual_gpu or "CPU").upper()
                reused = bool(isinstance(res, dict) and res.get("reused"))
                log_cb(
                    job_id,
                    f"✅ 账号 [{acc}] {actual_label} 运行时已就绪{'（复用热机）' if reused else ''}。",
                )
                return (acc, (str(actual_gpu).upper() if actual_gpu else None), sess), False, ""
            except Exception as exc:
                if mode == "pro":
                    update_job_cb(job_id, pending_pro_runtime=None)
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
                        log_cb(job_id, f"♻️ 分配请求超时后已成功领养账号 [{acc}] 云端实例（{adopted_sess}）。")
                        return (acc, norm_gpu, adopted_sess), False, ""
                err_kind, zh_hint = _classify_gpu_provision_error(err_str, getattr(exc, "code", ""))
                if err_kind == "out_of_stock":
                    local_err = f"{acc} ({hw_label}): {exc}"
                    saw_retryable = True
                    log_cb(job_id, f"⚠️ 账号 [{acc}] {hw_label} 暂时无空闲算力（{exc}）")
                    continue
                if err_kind in {"too_many_runtimes", "auth"}:
                    hard_failed_accounts.add(acc)
                if err_kind == "too_many_runtimes":
                    update_job_cb(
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
                    log_cb(job_id, f"❌ 账号 [{acc}] {hw_label} 快速中止（不盲等）：{zh_hint}")
                else:
                    local_err = f"{acc} ({hw_label}): {exc}"
                    log_cb(job_id, f"❌ 账号 [{acc}] {hw_label} 分配失败：{exc}")
        return None, saw_retryable, local_err

    # Phase 1: Try GPU targets (with optional low-frequency waiting_gpu queue on 503/capacity)
    if gpu_targets:
        primary_label = gpu_targets[0]
        raw_max_min = 30.0 if wait_gpu_max_minutes is None else float(wait_gpu_max_minutes)
        raw_interval = 60.0 if wait_gpu_interval_sec is None else float(wait_gpu_interval_sec)
        max_wait_sec = max(0.5, raw_max_min * 60.0)
        interval_sec = max(0.05, raw_interval)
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
                log_cb(
                    job_id,
                    f"⏱️ 排队等待 {primary_label} 已达上限（{wait_gpu_max_minutes:g} 分钟），共尝试 {attempt} 次仍无空闲卡。",
                )
                break

            elapsed_min = elapsed / 60.0
            stage_msg = (
                f"没有空闲的 {primary_label}，正在低频排队（第 {attempt} 次询问 · "
                f"已等 {elapsed_min:.1f}/{wait_gpu_max_minutes:g} 分钟，不耗算力）"
            )
            update_job_cb(
                job_id,
                status="waiting_gpu",
                stage_label=stage_msg,
                wait_attempt=attempt,
                wait_elapsed_sec=round(elapsed, 1),
                wait_max_sec=round(max_wait_sec, 1),
            )
            if attempt == 1:
                log_cb(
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
            update_job_cb(job_id, status="provisioning", stage_label="正在切换至免费 CPU 运行时...")
            log_cb(job_id, "🔄 切换至免费 CPU (asr-cpu-task) 继续执行转写...")
        got, _, err_txt = _try_once(None, cpu_sess)
        if got is not None:
            return got
        if err_txt:
            last_err = err_txt

    raise RuntimeError(last_err)
