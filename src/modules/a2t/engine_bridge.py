"""A2T engine discovery, local ffprobe probing, hardware routing, and multi-format transcript export."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from ...core.storage_utils import find_ffmpeg_binaries, safe_decode
except (ImportError, ValueError):
    from core.storage_utils import find_ffmpeg_binaries, safe_decode  # type: ignore

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

SUPPORTED_MEDIA_EXTS = frozenset({
    ".wav", ".m4a", ".mp3", ".flac", ".ogg", ".aac", ".opus", ".wma",
    ".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts",
})
SUPPORTED_VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts"})
SUPPORTED_ARCHIVE_EXTS = frozenset({".zip"})


class A2TEngineBridge:
    """Locates funasr_transcribe.py (sibling colab-bridge or portable vendor) and probes local media."""

    def __init__(self, base_dir: Path, engine_dir_override: str = "") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.engine_dir_override = (engine_dir_override or "").strip()

    def resolve_funasr_script(self) -> Optional[Path]:
        candidates: List[Path] = []
        if self.engine_dir_override:
            ov = Path(self.engine_dir_override).expanduser()
            candidates.append(ov if ov.is_file() else ov / "funasr_transcribe.py")
        # 1. Sibling tools/colab-bridge/examples/funasr_transcribe.py (workspace SSOT)
        candidates.append(self.base_dir.parent / "colab-bridge" / "examples" / "funasr_transcribe.py")
        # 2. Portable bundled vendor/colab-a2t-engine/funasr_transcribe.py
        candidates.append(self.base_dir / "vendor" / "colab-a2t-engine" / "funasr_transcribe.py")
        for cand in candidates:
            try:
                resolved = cand.resolve()
                if resolved.is_file():
                    return resolved
            except OSError:
                continue
        return None

    def health_check(self) -> Dict[str, Any]:
        script = self.resolve_funasr_script()
        return {
            "ok": script is not None,
            "script_path": str(script) if script else "",
            "ffmpeg": find_ffmpeg_binaries(),
        }

    def probe_media_file(self, file_path: Path) -> Dict[str, Any]:
        p = Path(file_path).resolve()
        ext = p.suffix.lower()
        size_bytes = p.stat().st_size if p.is_file() else 0
        size_mb = round(size_bytes / (1024.0 * 1024.0), 2)
        info: Dict[str, Any] = {
            "path": str(p),
            "name": p.name,
            "ext": ext,
            "is_zip": ext in SUPPORTED_ARCHIVE_EXTS,
            "is_video": ext in SUPPORTED_VIDEO_EXTS,
            "size_bytes": size_bytes,
            "size_mb": size_mb,
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "codec": "",
            "probed": False,
        }
        if not p.is_file() or info["is_zip"]:
            return info

        ff = find_ffmpeg_binaries()
        ffprobe_exe = str(ff.get("ffprobe") or "").strip()
        if not ffprobe_exe:
            return info

        cmd = [
            ffprobe_exe,
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(p),
        ]
        try:
            kwargs: Dict[str, Any] = {"capture_output": True, "timeout": 8}
            if os.name == "nt":
                kwargs["creationflags"] = CREATE_NO_WINDOW
            proc = subprocess.run(cmd, **kwargs)
            if proc.returncode != 0:
                return info
            data = json.loads(safe_decode(proc.stdout) or "{}")
            fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
            dur_raw = fmt.get("duration")
            if dur_raw is not None:
                try:
                    info["duration_sec"] = round(max(0.0, float(dur_raw)), 2)
                except (TypeError, ValueError):
                    pass
            streams = data.get("streams") if isinstance(data.get("streams"), list) else []
            for st in streams:
                if isinstance(st, dict) and st.get("codec_type") == "audio":
                    info["codec"] = str(st.get("codec_name") or "")
                    try:
                        info["sample_rate"] = int(st.get("sample_rate") or 0)
                    except (TypeError, ValueError):
                        pass
                    try:
                        info["channels"] = int(st.get("channels") or 0)
                    except (TypeError, ValueError):
                        pass
                    if info["duration_sec"] <= 0 and st.get("duration") is not None:
                        try:
                            info["duration_sec"] = round(max(0.0, float(st["duration"])), 2)
                        except (TypeError, ValueError):
                            pass
                    break
            info["probed"] = True
        except Exception:
            pass
        return info


def estimate_transcribe_seconds(
    total_duration_sec: float,
    hardware: str,
    *,
    warm_runtime: bool = False,
    num_workers: int = 1,
) -> float:
    """Estimate end-to-end transcription wall-clock seconds based on empirical Colab benchmarks."""
    dur = max(0.0, float(total_duration_sec or 0.0))
    workers = max(1, int(num_workers or 1))
    hw = (hardware or "CPU").strip().upper()
    if hw == "CPU":
        rtf = 0.34
        cold_overhead = 0.0 if warm_runtime else 65.0
    elif hw in {"L4", "A100", "H100"}:
        rtf = 0.05
        cold_overhead = 0.0 if warm_runtime else 70.0
    else:
        # T4 GPU
        rtf = 0.075
        cold_overhead = 0.0 if warm_runtime else 75.0
    return round(cold_overhead + (dur * rtf) / workers, 1)


def plan_hardware_route(
    *,
    mode: str,
    free_strategy: str = "auto",
    pro_gpu: str = "T4",
    total_duration_sec: float = 0.0,
    free_cpu_max_minutes: float = 15.0,
    available_accounts: Optional[Sequence[Dict[str, Any]]] = None,
    selected_accounts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Deterministic Free/Pro hard-isolated hardware & account routing planner."""
    norm_mode = "pro" if str(mode or "").strip().lower() == "pro" else "free"
    norm_strategy = str(free_strategy or "auto").strip().lower()
    if norm_strategy not in {"auto", "cpu", "t4"}:
        norm_strategy = "auto"

    selected_set = {str(a).strip() for a in (selected_accounts or []) if str(a).strip()}
    eligible: List[Dict[str, Any]] = []
    for acc in (available_accounts or []):
        if not isinstance(acc, dict):
            continue
        name = str(acc.get("account") or "").strip()
        tier = str(acc.get("tier") or "free").strip().lower()
        if not name:
            continue
        if norm_mode == "free" and tier != "free":
            continue
        if norm_mode == "pro" and tier != "pro":
            continue
        if selected_set and name not in selected_set:
            continue
        eligible.append(acc)

    if norm_mode == "pro":
        gpu_norm = str(pro_gpu or "T4").strip().upper()
        if gpu_norm not in {"T4", "L4", "A100", "H100", "G4"}:
            gpu_norm = "T4"
        fallback_chain: List[Optional[str]] = [gpu_norm]
        if gpu_norm != "T4":
            fallback_chain.append("T4")
        reason = f"Pro 付费模式：锁定 Pro 账号使用 {gpu_norm} GPU 极速转写"
        return {
            "mode": "pro",
            "primary_gpu": gpu_norm,
            "fallback_chain": fallback_chain,
            "session_prefix": "asr-pro-task",
            "eligible_accounts": [str(a["account"]) for a in eligible],
            "reason": reason,
            "estimated_sec": estimate_transcribe_seconds(
                total_duration_sec, gpu_norm, num_workers=max(1, len(eligible))
            ),
        }

    # Free mode: strictly Free accounts only (never touch Pro CCU)
    threshold_sec = max(60.0, float(free_cpu_max_minutes or 15.0) * 60.0)
    dur = max(0.0, float(total_duration_sec or 0.0))

    if norm_strategy == "cpu":
        primary_gpu = None
        fallback_chain = [None]
        session_prefix = "asr-cpu-task"
        reason = "免费模式（强制 CPU）：0 排队、免 503 抢卡，适合指定免费账号稳定跑完"
    elif norm_strategy == "t4":
        primary_gpu = "T4"
        fallback_chain = ["T4", None]
        session_prefix = "asr-t4-task"
        reason = "免费模式（优先 T4 GPU）：GPU 满载/503 时自动无缝回退至免费 CPU"
    else:
        if dur > 0 and dur <= threshold_sec:
            primary_gpu = None
            fallback_chain = [None]
            session_prefix = "asr-cpu-task"
            reason = f"智能路由：总时长 {dur / 60.0:.1f} 分钟 <= {free_cpu_max_minutes:.0f} 分钟，优先免费 CPU（免抢卡、立即可跑）"
        else:
            primary_gpu = "T4"
            fallback_chain = ["T4", None]
            session_prefix = "asr-t4-task"
            if dur > 0:
                reason = f"智能路由：总时长 {dur / 60.0:.1f} 分钟 > {free_cpu_max_minutes:.0f} 分钟，优先免费 T4 GPU（满载自动降级 CPU）"
            else:
                reason = "智能路由：待测时长/压缩包，优先免费 T4 GPU（满载自动降级 CPU）"

    return {
        "mode": "free",
        "primary_gpu": primary_gpu,
        "fallback_chain": fallback_chain,
        "session_prefix": session_prefix,
        "eligible_accounts": [str(a["account"]) for a in eligible],
        "reason": reason,
        "estimated_sec": estimate_transcribe_seconds(
            dur, primary_gpu or "CPU", num_workers=max(1, len(eligible))
        ),
    }


def format_ms_clock(ms: int) -> str:
    ms = max(0, int(ms))
    total_sec = ms // 1000
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_ms_srt(ms: int) -> str:
    ms = max(0, int(ms))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def format_ms_vtt(ms: int) -> str:
    ms = max(0, int(ms))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d}.{rem:03d}"


def apply_review_to_segments(
    segments: Sequence[Dict[str, Any]],
    speaker_map: Optional[Dict[str, str]] = None,
    text_overrides: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Apply speaker rename map and optional per-segment text edits without mutating originals."""
    smap = {str(k): str(v).strip() for k, v in (speaker_map or {}).items() if str(v or "").strip()}
    tover = {str(k): str(v) for k, v in (text_overrides or {}).items()}
    out: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments or []):
        if not isinstance(seg, dict):
            continue
        raw_spk = str(seg.get("speaker") or "").strip()
        mapped_spk = smap.get(raw_spk, raw_spk) if raw_spk else ""
        raw_text = str(seg.get("text") or "").strip()
        final_text = tover.get(str(idx), raw_text).strip()
        start_ms = int(seg.get("start_ms") or 0)
        end_ms = int(seg.get("end_ms") or max(start_ms, start_ms + 500))
        out.append({
            "index": idx,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "raw_speaker": raw_spk,
            "speaker": mapped_spk,
            "text": final_text,
        })
    return out


def render_export_content(
    *,
    fmt: str,
    title: str,
    segments: Sequence[Dict[str, Any]],
    full_text: str = "",
    speaker_map: Optional[Dict[str, str]] = None,
    text_overrides: Optional[Dict[str, str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, str]:
    """Render transcript in txt / srt / vtt / md / json. Returns (content, media_type, ext)."""
    norm_fmt = str(fmt or "txt").strip().lower()
    reviewed = apply_review_to_segments(segments, speaker_map=speaker_map, text_overrides=text_overrides)

    if norm_fmt == "json":
        payload = {
            "title": title,
            "metadata": metadata or {},
            "speaker_map": speaker_map or {},
            "full_text": "\n".join(s["text"] for s in reviewed if s["text"]) or full_text,
            "segments": reviewed,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "application/json; charset=utf-8", ".json"

    if norm_fmt == "srt":
        blocks: List[str] = []
        for i, seg in enumerate(reviewed, start=1):
            if not seg["text"]:
                continue
            prefix = f"{seg['speaker']}: " if seg["speaker"] else ""
            blocks.append(
                f"{i}\n{format_ms_srt(seg['start_ms'])} --> {format_ms_srt(seg['end_ms'])}\n{prefix}{seg['text']}"
            )
        return "\n\n".join(blocks) + ("\n" if blocks else ""), "text/plain; charset=utf-8", ".srt"

    if norm_fmt == "vtt":
        blocks = ["WEBVTT"]
        for seg in reviewed:
            if not seg["text"]:
                continue
            prefix = f"<v {seg['speaker']}>" if seg["speaker"] else ""
            blocks.append(
                f"{format_ms_vtt(seg['start_ms'])} --> {format_ms_vtt(seg['end_ms'])}\n{prefix}{seg['text']}"
            )
        return "\n\n".join(blocks) + "\n", "text/vtt; charset=utf-8", ".vtt"

    if norm_fmt == "md":
        lines = [f"# {title}", ""]
        if metadata:
            dur = metadata.get("duration_sec")
            hw = metadata.get("hardware") or metadata.get("device") or ""
            meta_parts: List[str] = []
            if dur:
                meta_parts.append(f"时长: `{format_ms_clock(int(float(dur) * 1000))}`")
            if hw:
                meta_parts.append(f"算力: `{hw}`")
            if meta_parts:
                lines.append("> " + " | ".join(meta_parts))
                lines.append("")
        if reviewed:
            for seg in reviewed:
                if not seg["text"]:
                    continue
                ts = format_ms_clock(seg["start_ms"])
                spk = f" **{seg['speaker']}**" if seg["speaker"] else ""
                lines.append(f"- `[{ts}]`{spk}：{seg['text']}")
        elif full_text:
            lines.append(full_text)
        return "\n".join(lines) + "\n", "text/markdown; charset=utf-8", ".md"

    # Default: txt
    lines = []
    if reviewed:
        for seg in reviewed:
            if not seg["text"]:
                continue
            ts = format_ms_clock(seg["start_ms"])
            spk = f" {seg['speaker']}:" if seg["speaker"] else ""
            lines.append(f"[{ts}]{spk} {seg['text']}")
    elif full_text:
        lines.append(full_text)
    return "\n".join(lines) + "\n", "text/plain; charset=utf-8", ".txt"
