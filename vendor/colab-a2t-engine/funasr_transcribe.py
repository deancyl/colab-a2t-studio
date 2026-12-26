"""Reusable FunASR (paraformer-zh / SeACo-Paraformer + fsmn-vad + ct-punc + cam++) meeting ASR pipeline for Google Colab.

Environment variables:
    ASR_MODE           Execution mode: 'full' (default), 'setup', 'setup_start', 'setup_status',
                       'setup_worker', 'transcribe', 'transcribe_start', 'transcribe_status',
                       or 'transcribe_worker'.
    ASR_ENGINE         ASR backbone: 'auto' (default: uses 'seaco' when hotwords are present, else 'funasr'),
                       'funasr' (paraformer-zh), or 'seaco' (SeACo-Paraformer).
    ASR_HUB            Model hub: 'hf' (default, HuggingFace fast CDN with auto-fallback to 'ms'),
                       'ms' (ModelScope), or 'auto'.
    ASR_USE_PUNC       '1' (default) enables ct-punc punctuation model; '0' skips it to save 1.13GB.
    ASR_USE_SPK        '1' (default) enables cam++ speaker diarization; '0' skips it for ~25-35% speedup on single-speaker audio.
    ASR_SETUP_DIR      Directory for async setup status.json and setup.log (default: /content/a2t_setup).
    ASR_SCRIPT_PATH    Remote script path used by async *_start (default: /content/a2t_bin/funasr_transcribe.py).
    ASR_JOB_CONFIG     Internal path to JSON config for async transcribe_worker.
    ASR_INPUT          Single audio/video path, HTTP(S) URL, .zip archive, directory path, or comma/newline-separated
                       list of paths. Default: official FunASR Chinese sample vad_example.wav.
    ASR_OUT_DIR        Output directory for transcript.{txt,md,srt,json} and transcript_bundle.zip.
                       Default: /content/asr_out
    ASR_WORK_DIR       Temporary work directory (default: /content/asr_work).
    ASR_MANAGED_IN_DIR Managed upload root safe for auto-cleanup (default: /content/a2t_in).
    ASR_HOTWORDS_B64   Base64-encoded UTF-8 newline-delimited hotwords (preferred; preserves multi-word phrases like "Google Colab").
    ASR_HOTWORDS       Space- or newline-separated hotword list (optional, legacy fallback).
    ASR_HOTWORDS_FILE  Path to a UTF-8 hotwords file (optional, merged with ASR_HOTWORDS_B64 / ASR_HOTWORDS).
    ASR_SPK_NUM        Optional integer speaker count hint (preset_spk_num).
    ASR_BATCH_SIZE_S   Batch window in seconds (default: 300 on GPU, 60 on CPU).
    ASR_NCPU           CPU thread count when running on CPU (default: os.cpu_count() or 2).
    ASR_CLEANUP_WORK   '1' (default) deletes temporary normalized_16k.wav after each run.
    ASR_CLEANUP_INPUT  '1' (default) deletes source audio files inside ASR_MANAGED_IN_DIR after success.
    ASR_BUNDLE_ZIP     '1' (default) bundles generated outputs into transcript_bundle.zip.
    ASR_MAX_RUNTIME_SEC Optional watchdog max runtime seconds; invokes Colab runtime.unassign()
                       only if exceeded (cancelled normally on exit).
"""

from __future__ import annotations

import base64
import contextlib
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

DEFAULT_TEST_URL = "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/vad_example.wav"
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
NOISY_LOG_PATTERNS = (
    "HTTP Request: HEAD https://huggingface.co/",
    "HTTP Request: GET https://huggingface.co/api/",
    "SyntaxWarning: invalid escape sequence",
    "pydub/utils.py:",
)
WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
SEACO_MODEL_ID = "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
HF_MODELS: Dict[str, str] = {
    "model": "funasr/paraformer-zh",
    "vad_model": "funasr/fsmn-vad",
    "punc_model": "funasr/ct-punc",
    "spk_model": "funasr/campplus",
}
MS_MODELS: Dict[str, str] = {
    "model": "paraformer-zh",
    "vad_model": "fsmn-vad",
    "punc_model": "ct-punc",
    "spk_model": "cam++",
}
HF_SEACO_MODELS: Dict[str, str] = {
    "model": SEACO_MODEL_ID,
    "vad_model": "funasr/fsmn-vad",
    "punc_model": "funasr/ct-punc",
    "spk_model": "funasr/campplus",
}
MS_SEACO_MODELS: Dict[str, str] = {
    "model": SEACO_MODEL_ID,
    "vad_model": "fsmn-vad",
    "punc_model": "ct-punc",
    "spk_model": "cam++",
}
SUPPORTED_MEDIA_EXTS = {
    ".wav",
    ".m4a",
    ".mp3",
    ".flac",
    ".ogg",
    ".aac",
    ".wma",
    ".opus",
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".m4v",
    ".ts",
}
_CONSUMED_ENV_KEYS = (
    "ASR_MODE",
    "ASR_ENGINE",
    "ASR_HUB",
    "ASR_USE_PUNC",
    "ASR_USE_SPK",
    "ASR_SETUP_DIR",
    "ASR_SCRIPT_PATH",
    "ASR_JOB_CONFIG",
    "ASR_INPUT",
    "ASR_OUT_DIR",
    "ASR_WORK_DIR",
    "ASR_MANAGED_IN_DIR",
    "ASR_HOTWORDS_B64",
    "ASR_HOTWORDS",
    "ASR_HOTWORDS_FILE",
    "ASR_SPK_NUM",
    "ASR_BATCH_SIZE_S",
    "ASR_NCPU",
    "ASR_CLEANUP_WORK",
    "ASR_CLEANUP_INPUT",
    "ASR_BUNDLE_ZIP",
    "ASR_MAX_RUNTIME_SEC",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    data = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _silence_noisy_loggers() -> None:
    """Suppress verbose HF/httpx request logs and benign third-party SyntaxWarnings."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    for name in ("httpx", "httpcore", "huggingface_hub", "huggingface_hub.utils._http"):
        logging.getLogger(name).setLevel(logging.WARNING)


def _tail_lines(path: Path, max_lines: int = 25) -> List[str]:
    if not path.is_file():
        return []
    try:
        raw = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return []
    cleaned: List[str] = []
    for line in raw.replace("\r\n", "\n").split("\n"):
        if "\r" in line:
            line = line.rsplit("\r", 1)[-1]
        line = ANSI_ESCAPE_RE.sub("", line).strip()
        if line:
            cleaned.append(line)
    filtered = [ln for ln in cleaned if not any(pat in ln for pat in NOISY_LOG_PATTERNS)]
    effective = filtered if filtered else cleaned
    return effective[-max_lines:]


def _ensure_a2t_dirs(managed_in_dir: Path) -> None:
    if os.name != "nt" or os.environ.get("ASR_MANAGED_IN_DIR"):
        with contextlib.suppress(OSError):
            managed_in_dir.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                Path("/content/a2t_out").mkdir(parents=True, exist_ok=True)


def _start_watchdog_timer(env_name: str) -> Optional[threading.Timer]:
    """Arm an optional self-destruct Colab runtime timer to prevent hung Pro billing."""
    raw = (os.environ.get(env_name) or "").strip()
    if not raw:
        return None
    try:
        max_sec = float(raw)
    except ValueError:
        return None
    if max_sec <= 0:
        return None

    def _on_timeout() -> None:
        print(f"[watchdog] {env_name}={max_sec}s exceeded; invoking Colab runtime.unassign()", flush=True)
        with contextlib.suppress(Exception):
            from google.colab import runtime  # type: ignore[import-not-found]

            runtime.unassign()

    timer = threading.Timer(max_sec, _on_timeout)
    timer.daemon = True
    timer.start()
    return timer


def ensure_dependencies() -> None:
    """Install funasr, modelscope, soundfile, and huggingface_hub if missing without upgrading torch."""
    os.environ.setdefault("TQDM_MININTERVAL", "5")
    missing = []
    for mod, pkg in (
        ("funasr", "funasr"),
        ("modelscope", "modelscope"),
        ("soundfile", "soundfile"),
        ("huggingface_hub", "huggingface_hub"),
    ):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"[setup] Installing missing packages (preserving preinstalled torch): {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            timeout=300,
        )


def format_hms(ms: int) -> str:
    total_sec = max(0, int(ms) // 1000)
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_srt_time(ms: int) -> str:
    ms_int = max(0, int(ms))
    total_sec, milli = divmod(ms_int, 1000)
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def load_hotwords_list() -> List[str]:
    """Load deduplicated hotwords prioritizing ASR_HOTWORDS_B64 (preserves multi-word phrases),
    with backward-compatible fallback/merge for ASR_HOTWORDS and ASR_HOTWORDS_FILE."""
    seen: set[str] = set()
    ordered: List[str] = []

    def _add_entry(entry: str) -> None:
        cleaned = entry.strip()
        if not cleaned or cleaned.startswith("#"):
            return
        if cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)

    raw_b64 = (os.environ.get("ASR_HOTWORDS_B64") or "").strip()
    if raw_b64:
        try:
            decoded = base64.b64decode(raw_b64.encode("ascii")).decode("utf-8", errors="replace")
            for line in decoded.splitlines():
                _add_entry(line)
        except Exception as exc:
            print(f"[hotwords] Warning: failed to decode ASR_HOTWORDS_B64 ({exc}); falling back", flush=True)

    raw_env = (os.environ.get("ASR_HOTWORDS") or "").strip()
    if raw_env:
        for line in raw_env.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for token in stripped.split():
                _add_entry(token)

    hw_file = (os.environ.get("ASR_HOTWORDS_FILE") or "").strip()
    if hw_file:
        p = Path(hw_file)
        if p.exists():
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                _add_entry(line)

    return ordered


def load_hotwords() -> str:
    """Return hotwords as a string (newline-joined if any phrase contains whitespace, else space-joined)."""
    entries = load_hotwords_list()
    if not entries:
        return ""
    if any(any(ch.isspace() for ch in item) for item in entries):
        return "\n".join(entries)
    return " ".join(entries)


def resolve_engine(engine_req: str = "auto", hotwords: str = "") -> str:
    """Resolve ASR_ENGINE ('auto' | 'funasr' | 'seaco') into concrete engine ('funasr' | 'seaco')."""
    req = (engine_req or "auto").strip().lower()
    if req not in {"auto", "funasr", "seaco"}:
        raise ValueError(f"Unsupported ASR_ENGINE: {engine_req!r}. Expected 'auto', 'funasr', or 'seaco'.")
    if req == "auto":
        return "seaco" if (hotwords or "").strip() else "funasr"
    return req


def _sanitize_archive_part(part: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", part).strip().rstrip(".")
    if not cleaned or cleaned in {".", ".."}:
        return "_item"
    stem = Path(cleaned).stem.upper()
    if stem in WINDOWS_RESERVED_NAMES:
        return f"_{cleaned}"
    return cleaned


def _extract_input_zip(zip_path: Path, extract_root: Path) -> List[str]:
    """Safely extract supported media files from a .zip archive with Zip-Slip protection."""
    base_dir = extract_root.resolve()
    if base_dir.exists():
        shutil.rmtree(base_dir, ignore_errors=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    extracted: List[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_parts = [p for p in Path(info.filename).parts if p not in {"", "/", "\\", "."}]
            if any(p == ".." for p in raw_parts):
                raise ValueError(f"Unsafe zip entry path traversal blocked: {info.filename}")
            if not raw_parts or any(p == "__MACOSX" or p.startswith(".") for p in raw_parts):
                continue
            safe_parts = [_sanitize_archive_part(p) for p in raw_parts]
            rel_path = Path(*safe_parts)
            if rel_path.suffix.lower() not in SUPPORTED_MEDIA_EXTS:
                continue
            dest = (base_dir / rel_path).resolve()
            if not dest.is_relative_to(base_dir):
                raise ValueError(f"Zip entry escapes extract root: {info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, open(dest, "wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted.append(dest)

    extracted.sort(key=lambda p: p.relative_to(base_dir).as_posix().lower())
    if not extracted:
        raise FileNotFoundError(f"No supported audio/video files found inside zip archive: {zip_path}")
    return [str(p) for p in extracted]


def _probe_duration_sec(input_item: str) -> float:
    """Best-effort local media duration probe via ffprobe or soundfile (returns 0.0 if unknown)."""
    if not input_item or input_item.startswith(("http://", "https://")):
        return 0.0
    p = Path(input_item)
    if not p.is_file():
        return 0.0
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        with contextlib.suppress(Exception):
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(p),
                ],
                capture_output=True,
                timeout=10,
            )
            if proc.returncode == 0:
                val = float((proc.stdout or b"").decode("utf-8", errors="ignore").strip() or "0")
                if val > 0:
                    return val
    with contextlib.suppress(Exception):
        import soundfile as sf

        info = sf.info(str(p))
        if info.duration and info.duration > 0:
            return float(info.duration)
    return 0.0


def resolve_inputs(
    input_spec: str,
    *,
    extract_root: Optional[Path] = None,
) -> tuple[List[str], bool]:
    """Resolve a single path/URL, a .zip archive, a directory, or a multi-path string into ordered media inputs."""
    spec = input_spec.strip()
    if spec.startswith(("http://", "https://")):
        return [spec], False

    candidate = Path(spec)
    if candidate.is_file() and candidate.suffix.lower() == ".zip":
        target_dir = extract_root or (candidate.parent / f".unzipped_{candidate.stem}")
        files = _extract_input_zip(candidate, target_dir)
        return files, True

    if candidate.is_dir():
        files = sorted(
            (p for p in candidate.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTS),
            key=lambda p: p.name.lower(),
        )
        if not files:
            raise FileNotFoundError(f"No supported audio/video files found in directory: {spec}")
        return [str(p) for p in files], True

    if not candidate.exists() and ("\n" in spec or "," in spec):
        items = [part.strip() for part in spec.replace("\n", ",").split(",") if part.strip()]
        if items:
            return items, len(items) > 1

    return [spec], False


def create_bundle_zip(out_dir: Path) -> Path:
    """Package all non-zip files inside out_dir into transcript_bundle.zip."""
    zip_path = out_dir / "transcript_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() != ".zip":
                zf.write(file_path, arcname=file_path.relative_to(out_dir).as_posix())
    return zip_path


def _cleanup_managed_input(input_item: str, managed_in_dir: Path) -> None:
    """Delete source media after success only if it resides strictly inside managed_in_dir."""
    if input_item.startswith(("http://", "https://")):
        return
    with contextlib.suppress(OSError, ValueError):
        src = Path(input_item).resolve()
        root = managed_in_dir.resolve()
        if src != root and src.is_relative_to(root) and src.is_file():
            src.unlink()
            parent = src.parent
            while parent != root:
                if any(parent.iterdir()):
                    break
                parent.rmdir()
                parent = parent.parent


def prepare_audio(input_spec: str, work_dir: Path) -> tuple[Path, float]:
    """Download URL if needed and normalize audio to 16kHz mono PCM WAV."""
    import soundfile as sf

    work_dir.mkdir(parents=True, exist_ok=True)
    if input_spec.startswith(("http://", "https://")):
        suffix = Path(input_spec.split("?")[0]).suffix or ".wav"
        raw_path = work_dir / f"raw_input{suffix}"
        print(f"[audio] Downloading {input_spec} -> {raw_path}", flush=True)
        urllib.request.urlretrieve(input_spec, raw_path)
    else:
        raw_path = Path(input_spec)
        if not raw_path.exists():
            raise FileNotFoundError(f"Input audio/video not found: {raw_path}")

    wav_path = work_dir / "normalized_16k.wav"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg normalization failed:\n{proc.stderr}")
    else:
        wav_path = raw_path

    info = sf.info(str(wav_path))
    duration_sec = float(info.duration) if info.duration else 0.0
    return wav_path, duration_sec


def parse_sentences(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized sentence records from FunASR output item."""
    raw_sents = item.get("sentence_info") or []
    sentences: List[Dict[str, Any]] = []
    if raw_sents:
        for idx, sent in enumerate(raw_sents, start=1):
            text = str(sent.get("text") or "").strip()
            if not text:
                continue
            spk = sent.get("spk", 0)
            start_ms = int(sent.get("start") or 0)
            end_ms = int(sent.get("end") or start_ms)
            sentences.append(
                {
                    "index": idx,
                    "spk": str(spk),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": text,
                }
            )
    else:
        full_text = str(item.get("text") or "").strip()
        if full_text:
            sentences.append(
                {
                    "index": 1,
                    "spk": "0",
                    "start_ms": 0,
                    "end_ms": 0,
                    "text": full_text,
                }
            )
    return sentences


def export_outputs(
    *,
    out_dir: Path,
    sentences: List[Dict[str, Any]],
    full_text: str,
    meta: Dict[str, Any],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. transcript.txt
    txt_path = out_dir / "transcript.txt"
    txt_lines = [s["text"] for s in sentences] if sentences else ([full_text] if full_text else [])
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    # 2. transcript.srt
    srt_path = out_dir / "transcript.srt"
    srt_blocks: List[str] = []
    for idx, s in enumerate(sentences, start=1):
        start_str = format_srt_time(s["start_ms"])
        end_str = format_srt_time(max(s["end_ms"], s["start_ms"] + 500))
        srt_blocks.append(f"{idx}\n{start_str} --> {end_str}\n[说话人 {s['spk']}] {s['text']}\n")
    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

    # 3. transcript.md (merge consecutive turns by the same speaker)
    md_path = out_dir / "transcript.md"
    turns: List[Dict[str, Any]] = []
    for s in sentences:
        if turns and turns[-1]["spk"] == s["spk"]:
            turns[-1]["end_ms"] = max(turns[-1]["end_ms"], s["end_ms"])
            turns[-1]["texts"].append(s["text"])
        else:
            turns.append(
                {
                    "spk": s["spk"],
                    "start_ms": s["start_ms"],
                    "end_ms": s["end_ms"],
                    "texts": [s["text"]],
                }
            )

    md_lines = [
        "# 语音转写与说话人分离结果 (FunASR)",
        "",
        f"- **设备**：`{meta['gpu_name']}` (`{meta['device']}`)",
        f"- **音频时长**：{meta['audio_duration_sec']:.2f}s | **推理耗时**：{meta['inference_sec']:.2f}s | **RTF**：{meta['rtf']:.4f}",
        f"- **峰值显存**：{meta['peak_vram_mb']:.1f} MB | **识别句数**：{len(sentences)} | **说话人数**：{meta['speaker_count']}",
        f"- **热词**：`{meta['hotwords'] or '(无)'}`",
        "",
        "---",
        "",
    ]
    for turn in turns:
        ts = f"[{format_hms(turn['start_ms'])} - {format_hms(turn['end_ms'])}]"
        md_lines.append(f"### {ts} 说话人 {turn['spk']}")
        md_lines.append("".join(turn["texts"]))
        md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 4. transcript.json
    json_path = out_dir / "transcript.json"
    payload = {
        "engine": meta.get("engine", "funasr"),
        "device": meta.get("device", ""),
        "duration_sec": meta.get("audio_duration_sec", 0.0),
        "meta": meta,
        "full_text": full_text,
        "sentences": sentences,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "txt": str(txt_path),
        "srt": str(srt_path),
        "md": str(md_path),
        "json": str(json_path),
    }


def _resolve_ncpu(explicit: Any = None) -> int:
    """Resolve effective CPU thread count from explicit value, ASR_NCPU, or host CPU count."""
    raw = explicit if explicit not in (None, "") else (os.environ.get("ASR_NCPU") or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    return max(1, int(os.cpu_count() or 2))


def _resolve_batch_size_s(explicit: Any, device: str) -> int:
    """Resolve FunASR batch_size_s (default 60 on CPU to avoid 12GB OOM, 300 on GPU)."""
    if explicit not in (None, ""):
        try:
            val = int(explicit)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    return 60 if str(device).lower() == "cpu" else 300


def _hf_cache_has_repos(repo_ids: List[str]) -> bool:
    """Return True if all required HuggingFace repos already have a non-empty local snapshot."""
    hub_cache_env = (os.environ.get("HF_HUB_CACHE") or "").strip()
    if hub_cache_env:
        hub_root = Path(hub_cache_env)
    else:
        hf_home = (os.environ.get("HF_HOME") or "").strip()
        hub_root = (Path(hf_home) if hf_home else (Path.home() / ".cache" / "huggingface")) / "hub"
    if not hub_root.is_dir():
        return False
    for repo in repo_ids:
        snap_dir = hub_root / f"models--{repo.replace('/', '--')}" / "snapshots"
        if not snap_dir.is_dir():
            return False
        if not any(child.is_dir() and any(child.iterdir()) for child in snap_dir.iterdir()):
            return False
    return True


def get_or_load_model(
    device: str,
    *,
    hub: str = "hf",
    engine: str = "funasr",
    use_punc: bool = True,
    use_spk: bool = True,
    ncpu: Optional[int] = None,
) -> tuple[Any, float, bool, str]:
    """Return cached FunASR AutoModel on the target device or load it (HF-first with offline cache & MS fallback)."""
    from funasr import AutoModel

    hub_req = (hub or "hf").strip().lower()
    if hub_req not in {"hf", "ms", "auto"}:
        raise ValueError(f"Unsupported ASR_HUB: {hub!r}. Expected 'hf', 'ms', or 'auto'.")
    engine_norm = (engine or "funasr").strip().lower()
    if engine_norm not in {"funasr", "seaco"}:
        raise ValueError(f"Unsupported resolved engine: {engine!r}. Expected 'funasr' or 'seaco'.")

    is_cpu = str(device).lower() == "cpu"
    effective_ncpu = _resolve_ncpu(ncpu) if is_cpu else None
    if is_cpu and effective_ncpu is not None:
        try:
            import torch

            if hasattr(torch, "set_num_threads"):
                torch.set_num_threads(effective_ncpu)
        except Exception:
            pass

    main_mod = sys.modules.get("__main__")
    cache = getattr(main_mod, "_COLAB_A2T_MODEL_CACHE", None) if main_mod is not None else None
    if (
        isinstance(cache, dict)
        and cache.get("device") == device
        and cache.get("engine", "funasr") == engine_norm
        and cache.get("use_punc") == use_punc
        and cache.get("use_spk", True) == use_spk
        and cache.get("ncpu") == effective_ncpu
        and cache.get("model") is not None
        and (hub_req in {"auto", "hf"} or cache.get("hub") == hub_req)
    ):
        cached_hub = str(cache.get("hub") or hub_req)
        print(f"[asr] Reusing warm cached FunASR ({engine_norm}) model on {device} (hub={cached_hub})", flush=True)
        return cache["model"], 0.0, True, cached_hub

    def _model_table(target_hub: str) -> Dict[str, str]:
        if engine_norm == "seaco":
            return HF_SEACO_MODELS if target_hub == "hf" else MS_SEACO_MODELS
        return HF_MODELS if target_hub == "hf" else MS_MODELS

    def _build_kwargs(target_hub: str) -> Dict[str, Any]:
        table = _model_table(target_hub)
        kw: Dict[str, Any] = {
            "model": table["model"],
            "vad_model": table["vad_model"],
            "hub": target_hub,
            "device": device,
            "disable_update": True,
        }
        if use_spk:
            kw["spk_model"] = table["spk_model"]
        if use_punc:
            kw["punc_model"] = table["punc_model"]
        if is_cpu and effective_ncpu is not None:
            kw["ncpu"] = effective_ncpu
        return kw

    def _load_with_optional_offline(target_hub: str) -> Any:
        kw = _build_kwargs(target_hub)
        if target_hub == "hf":
            table = _model_table("hf")
            required_repos = [table["model"], table["vad_model"]]
            if use_punc:
                required_repos.append(table["punc_model"])
            if use_spk:
                required_repos.append(table["spk_model"])
            if _hf_cache_has_repos(required_repos):
                prev_offline = os.environ.get("HF_HUB_OFFLINE")
                try:
                    os.environ["HF_HUB_OFFLINE"] = "1"
                    print("[asr] Local HF snapshot cache detected; loading offline (skipping HTTP checks)", flush=True)
                    return AutoModel(**kw)
                except Exception as offline_exc:
                    print(f"[asr] Offline HF cache load failed ({offline_exc}); retrying online HF", flush=True)
                finally:
                    if prev_offline is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev_offline
        return AutoModel(**kw)

    order = ["ms"] if hub_req == "ms" else ["hf", "ms"]
    last_exc: Optional[Exception] = None
    used_hub = order[0]
    model = None
    load_t0 = time.perf_counter()

    for idx, candidate_hub in enumerate(order):
        try:
            extra_info = f", ncpu={effective_ncpu}" if effective_ncpu is not None else ""
            print(
                f"[asr] Loading FunASR ({engine_norm}) models from hub={candidate_hub} "
                f"(use_punc={use_punc}, use_spk={use_spk}{extra_info})",
                flush=True,
            )
            model = _load_with_optional_offline(candidate_hub)
            used_hub = candidate_hub
            break
        except Exception as exc:
            last_exc = exc
            if idx < len(order) - 1:
                print(
                    f"[asr] Hub '{candidate_hub}' failed ({exc}); falling back to '{order[idx + 1]}'",
                    flush=True,
                )
            else:
                raise

    assert model is not None or last_exc is not None
    load_sec = time.perf_counter() - load_t0
    if main_mod is not None:
        setattr(
            main_mod,
            "_COLAB_A2T_MODEL_CACHE",
            {
                "device": device,
                "engine": engine_norm,
                "hub": used_hub,
                "use_punc": use_punc,
                "use_spk": use_spk,
                "ncpu": effective_ncpu,
                "model": model,
            },
        )
    return model, load_sec, False, used_hub


def _transcribe_single(
    *,
    input_spec: str,
    out_dir: Path,
    work_dir: Path,
    mode: str,
    device: str,
    gpu_name: str,
    use_cuda: bool,
    torch_mod: Any,
    hotwords: str,
    batch_size_s: int,
    preset_spk_num: Optional[int],
    cleanup_work: bool,
    cleanup_input: bool,
    managed_in_dir: Path,
    hub: str = "hf",
    engine: str = "auto",
    use_punc: bool = True,
    use_spk: bool = True,
    ncpu: Optional[int] = None,
) -> Dict[str, Any]:
    """Run FunASR inference on one audio/video source and return structured result."""
    if use_cuda and hasattr(torch_mod.cuda, "reset_peak_memory_stats"):
        torch_mod.cuda.reset_peak_memory_stats()

    resolved_engine = resolve_engine(engine, hotwords)
    wav_path, audio_duration_sec = prepare_audio(input_spec, work_dir)
    print(
        f"[asr] Engine={resolved_engine}, Device={device} ({gpu_name}), "
        f"audio={wav_path} ({audio_duration_sec:.2f}s)",
        flush=True,
    )

    hw_tmp_path: Optional[Path] = None
    try:
        model, load_sec, cache_hit, used_hub = get_or_load_model(
            device,
            hub=hub,
            engine=resolved_engine,
            use_punc=use_punc,
            use_spk=use_spk,
            ncpu=ncpu,
        )

        gen_kwargs: Dict[str, Any] = {
            "input": str(wav_path),
            "batch_size_s": batch_size_s,
            "sentence_timestamp": True,
            "disable_pbar": True,
        }
        if hotwords:
            if "\n" in hotwords:
                hw_tmp_path = work_dir / f"hotwords_{uuid.uuid4().hex[:8]}.txt"
                hw_lines = [ln.strip() for ln in hotwords.splitlines() if ln.strip()]
                hw_tmp_path.write_text("\n".join(hw_lines) + "\n", encoding="utf-8")
                gen_kwargs["hotword"] = str(hw_tmp_path)
            else:
                gen_kwargs["hotword"] = hotwords
        if use_spk and preset_spk_num is not None:
            gen_kwargs["preset_spk_num"] = preset_spk_num

        infer_t0 = time.perf_counter()
        res = model.generate(**gen_kwargs)
        infer_sec = time.perf_counter() - infer_t0

        peak_vram_mb = (
            torch_mod.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
        )

        first_item = res[0] if res else {}
        sentences = parse_sentences(first_item)
        full_text = str(first_item.get("text") or " ".join(s["text"] for s in sentences)).strip()
        speakers = sorted({s["spk"] for s in sentences})
        rtf = (infer_sec / audio_duration_sec) if audio_duration_sec > 0 else 0.0

        meta: Dict[str, Any] = {
            "engine": resolved_engine,
            "mode": mode,
            "hub": used_hub,
            "use_punc": use_punc,
            "use_spk": use_spk,
            "model_cache_hit": cache_hit,
            "input": input_spec,
            "device": device,
            "gpu_name": gpu_name,
            "batch_size_s": batch_size_s,
            "audio_duration_sec": round(audio_duration_sec, 3),
            "model_load_sec": round(load_sec, 3),
            "inference_sec": round(infer_sec, 3),
            "rtf": round(rtf, 4),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "speaker_count": len(speakers),
            "speakers": speakers,
            "sentence_count": len(sentences),
            "hotwords": hotwords,
        }
        if str(device).lower() == "cpu":
            meta["ncpu"] = _resolve_ncpu(ncpu)

        paths = export_outputs(
            out_dir=out_dir,
            sentences=sentences,
            full_text=full_text,
            meta=meta,
        )
        if cleanup_input:
            _cleanup_managed_input(input_spec, managed_in_dir)
    finally:
        if hw_tmp_path is not None:
            with contextlib.suppress(OSError):
                if hw_tmp_path.exists():
                    hw_tmp_path.unlink()
        if cleanup_work:
            temp_wav = work_dir / "normalized_16k.wav"
            with contextlib.suppress(OSError):
                if temp_wav.exists():
                    temp_wav.unlink()
            for raw_tmp in work_dir.glob("raw_input*"):
                with contextlib.suppress(OSError):
                    if raw_tmp.is_file():
                        raw_tmp.unlink()
        if use_cuda and hasattr(torch_mod.cuda, "empty_cache"):
            torch_mod.cuda.empty_cache()

    return {
        "meta": meta,
        "outputs": paths,
        "sentences": sentences,
    }


def _resolve_script_path(wait_sec: float = 5.0) -> Path:
    script_spec = (os.environ.get("ASR_SCRIPT_PATH") or "/content/a2t_bin/funasr_transcribe.py").strip()
    script_path = Path(script_spec)
    deadline = time.monotonic() + max(0.0, wait_sec)
    while not script_path.is_file():
        if "__file__" in globals():
            candidate = Path(__file__).resolve()
            if candidate.is_file():
                script_path = candidate
                break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Remote script not found at {script_path}. Upload funasr_transcribe.py first."
        )
    return script_path


def _run_transcription_job(
    cfg: Dict[str, Any],
    *,
    use_cuda: bool,
    device: str,
    gpu_name: str,
    torch_mod: Any,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute single or batch transcription job from a normalized config dictionary."""
    mode = str(cfg.get("mode") or "transcribe")
    input_spec = str(cfg.get("input_spec") or DEFAULT_TEST_URL).strip()
    out_dir = Path(cfg.get("out_dir") or "/content/asr_out")
    work_dir = Path(cfg.get("work_dir") or "/content/asr_work")
    managed_in_dir = Path(cfg.get("managed_in_dir") or "/content/a2t_in")
    hotwords = str(cfg.get("hotwords") or "")
    batch_size_s = _resolve_batch_size_s(cfg.get("batch_size_s"), device)
    ncpu = _resolve_ncpu(cfg.get("ncpu")) if str(device).lower() == "cpu" else None
    preset_spk_num = cfg.get("preset_spk_num")
    cleanup_work = bool(cfg.get("cleanup_work", True))
    cleanup_input = bool(cfg.get("cleanup_input", True))
    bundle_zip = bool(cfg.get("bundle_zip", True))
    hub = str(cfg.get("hub") or "hf")
    engine = str(cfg.get("engine") or "auto")
    use_punc = bool(cfg.get("use_punc", True))
    use_spk = bool(cfg.get("use_spk", True))

    input_is_zip = (
        not input_spec.startswith(("http://", "https://"))
        and Path(input_spec).is_file()
        and Path(input_spec).suffix.lower() == ".zip"
    )
    zip_extract_dir = (work_dir / "zip_inputs") if input_is_zip else None
    inputs, input_is_dir = resolve_inputs(input_spec, extract_root=zip_extract_dir)
    is_batch = input_is_dir or len(inputs) > 1
    total_files = len(inputs)
    probed_durations = [_probe_duration_sec(x) for x in inputs]
    total_audio_sec = round(sum(probed_durations), 3)
    default_rtf = (0.24 if not use_spk else 0.33) if str(device).lower() == "cpu" else 0.08

    def _emit_progress(
        *,
        stage: str,
        pct: float,
        current_index: int,
        completed_files: int,
        current_file: str,
        completed_audio_sec: float,
        avg_rtf: float,
        eta_sec: Optional[float],
    ) -> None:
        if on_progress is None:
            return
        payload: Dict[str, Any] = {
            "stage": stage,
            "progress_pct": round(min(99.0, max(0.0, pct)), 1),
            "device": device,
            "gpu_name": gpu_name,
            "total_files": total_files,
            "completed_files": completed_files,
            "current_index": current_index,
            "current_file": current_file,
            "total_audio_sec": total_audio_sec,
            "completed_audio_sec": round(completed_audio_sec, 3),
            "avg_rtf": round(avg_rtf, 4),
        }
        if eta_sec is not None:
            payload["eta_sec"] = round(max(0.0, eta_sec), 1)
        on_progress(payload)

    try:
        if not is_batch:
            init_eta = (total_audio_sec * default_rtf) if total_audio_sec > 0 else None
            _emit_progress(
                stage="transcribing",
                pct=25.0,
                current_index=1,
                completed_files=0,
                current_file=Path(inputs[0]).name,
                completed_audio_sec=0.0,
                avg_rtf=default_rtf,
                eta_sec=init_eta,
            )
            result = _transcribe_single(
                input_spec=inputs[0],
                out_dir=out_dir,
                work_dir=work_dir,
                mode=mode,
                device=device,
                gpu_name=gpu_name,
                use_cuda=use_cuda,
                torch_mod=torch_mod,
                hotwords=hotwords,
                batch_size_s=batch_size_s,
                preset_spk_num=preset_spk_num,
                cleanup_work=cleanup_work,
                cleanup_input=cleanup_input and not input_is_zip,
                managed_in_dir=managed_in_dir,
                hub=hub,
                engine=engine,
                use_punc=use_punc,
                use_spk=use_spk,
                ncpu=ncpu,
            )
            _emit_progress(
                stage="bundling",
                pct=96.0,
                current_index=1,
                completed_files=1,
                current_file=Path(inputs[0]).name,
                completed_audio_sec=float(result["meta"].get("audio_duration_sec") or total_audio_sec),
                avg_rtf=float(result["meta"].get("rtf") or default_rtf),
                eta_sec=2.0,
            )
            paths = dict(result["outputs"])
            if bundle_zip:
                zip_path = create_bundle_zip(out_dir)
                paths["zip"] = str(zip_path)
            if input_is_zip and cleanup_input:
                _cleanup_managed_input(input_spec, managed_in_dir)
            md_text = Path(paths["md"]).read_text(encoding="utf-8")
            summary: Dict[str, Any] = {
                "ok": True,
                "meta": result["meta"],
                "outputs": paths,
                "preview": result["sentences"][:8],
            }
            if len(md_text) <= 4000:
                summary["markdown"] = md_text
            return summary

        out_dir.mkdir(parents=True, exist_ok=True)
        items_summary: List[Dict[str, Any]] = []
        completed_audio_sec = 0.0
        completed_infer_sec = 0.0

        for idx, item in enumerate(inputs, start=1):
            cur_rtf = (
                (completed_infer_sec / completed_audio_sec)
                if completed_audio_sec > 0
                else default_rtf
            )
            rem_audio = max(0.0, total_audio_sec - completed_audio_sec) if total_audio_sec > 0 else 0.0
            est_eta = (rem_audio * cur_rtf) if total_audio_sec > 0 else None
            ratio = (
                (completed_audio_sec / total_audio_sec)
                if total_audio_sec > 0
                else ((idx - 1) / max(1, total_files))
            )
            _emit_progress(
                stage="transcribing",
                pct=20.0 + ratio * 74.0,
                current_index=idx,
                completed_files=idx - 1,
                current_file=Path(item).name,
                completed_audio_sec=completed_audio_sec,
                avg_rtf=cur_rtf,
                eta_sec=est_eta,
            )

            stem = Path(item).stem or f"item_{idx}"
            item_out = out_dir / f"{idx:02d}_{stem}"
            res_item = _transcribe_single(
                input_spec=item,
                out_dir=item_out,
                work_dir=work_dir,
                mode=mode,
                device=device,
                gpu_name=gpu_name,
                use_cuda=use_cuda,
                torch_mod=torch_mod,
                hotwords=hotwords,
                batch_size_s=batch_size_s,
                preset_spk_num=preset_spk_num,
                cleanup_work=cleanup_work,
                cleanup_input=cleanup_input and not input_is_zip,
                managed_in_dir=managed_in_dir,
                hub=hub,
                engine=engine,
                use_punc=use_punc,
                use_spk=use_spk,
                ncpu=ncpu,
            )
            meta_item = res_item["meta"]
            completed_audio_sec += float(meta_item.get("audio_duration_sec") or 0.0)
            completed_infer_sec += float(meta_item.get("inference_sec") or 0.0)
            items_summary.append(
                {
                    "index": idx,
                    "input": item,
                    "meta": meta_item,
                    "outputs": res_item["outputs"],
                }
            )
            post_rtf = (
                (completed_infer_sec / completed_audio_sec)
                if completed_audio_sec > 0
                else default_rtf
            )
            rem_after = max(0.0, total_audio_sec - completed_audio_sec) if total_audio_sec > 0 else 0.0
            ratio_after = (
                min(1.0, completed_audio_sec / total_audio_sec)
                if total_audio_sec > 0
                else (idx / max(1, total_files))
            )
            _emit_progress(
                stage="transcribing" if idx < total_files else "bundling",
                pct=20.0 + ratio_after * 75.0,
                current_index=idx,
                completed_files=idx,
                current_file=Path(item).name,
                completed_audio_sec=completed_audio_sec,
                avg_rtf=post_rtf,
                eta_sec=(rem_after * post_rtf) if total_audio_sec > 0 else (2.0 if idx == total_files else None),
            )

        batch_summary_path = out_dir / "batch_summary.json"
        batch_payload = {
            "ok": True,
            "mode": mode,
            "count": len(items_summary),
            "items": items_summary,
        }
        batch_summary_path.write_text(
            json.dumps(batch_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        batch_outputs: Dict[str, Any] = {
            "batch_summary": str(batch_summary_path),
        }
        if bundle_zip:
            batch_outputs["zip"] = str(create_bundle_zip(out_dir))
        if input_is_zip and cleanup_input:
            _cleanup_managed_input(input_spec, managed_in_dir)
        return {
            "ok": True,
            "batch": True,
            "count": len(items_summary),
            "items": items_summary,
            "outputs": batch_outputs,
        }
    finally:
        if cleanup_work and zip_extract_dir is not None and zip_extract_dir.exists():
            shutil.rmtree(zip_extract_dir, ignore_errors=True)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def main() -> None:
    wd_timer: Optional[threading.Timer] = None
    try:
        _silence_noisy_loggers()
        os.environ.setdefault("TQDM_MININTERVAL", "5")
        os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        wd_timer = _start_watchdog_timer("ASR_MAX_RUNTIME_SEC")
        mode = (os.environ.get("ASR_MODE") or "full").strip().lower()
        valid_modes = {
            "full",
            "setup",
            "setup_start",
            "setup_worker",
            "setup_status",
            "transcribe",
            "transcribe_start",
            "transcribe_worker",
            "transcribe_status",
        }
        if mode not in valid_modes:
            raise ValueError(
                f"Unsupported ASR_MODE: {mode!r}. Expected one of {sorted(valid_modes)}."
            )

        hub = (os.environ.get("ASR_HUB") or "hf").strip().lower()
        engine_req = (os.environ.get("ASR_ENGINE") or "auto").strip().lower()
        use_punc = _env_flag("ASR_USE_PUNC", default=True)
        use_spk = _env_flag("ASR_USE_SPK", default=True)
        setup_dir = Path(os.environ.get("ASR_SETUP_DIR") or "/content/a2t_setup")
        status_path = setup_dir / "status.json"
        log_path = setup_dir / "setup.log"
        managed_in_dir = Path(os.environ.get("ASR_MANAGED_IN_DIR") or "/content/a2t_in")
        out_dir = Path(os.environ.get("ASR_OUT_DIR") or "/content/asr_out")

        if mode == "setup_status":
            data = (
                json.loads(status_path.read_text(encoding="utf-8-sig"))
                if status_path.is_file()
                else {"state": "missing"}
            )
            pid = int(data.get("pid") or 0)
            alive = _pid_is_alive(pid) if pid else False
            if data.get("state") in {"starting", "installing", "downloading_models"} and pid and not alive:
                data["state"] = "crashed_or_exited"
            data["pid_alive"] = alive
            data["log_tail"] = _tail_lines(log_path, 20)
            print("=== FUNASR_SETUP_STATUS ===")
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return

        if mode == "setup_start":
            setup_dir.mkdir(parents=True, exist_ok=True)
            _ensure_a2t_dirs(managed_in_dir)
            script_path = _resolve_script_path()

            _atomic_write_json(
                status_path,
                {
                    "state": "starting",
                    "step": "init",
                    "hub": hub,
                    "use_punc": use_punc,
                    "progress_pct": 0.0,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            child_env = os.environ.copy()
            max_rt = (os.environ.get("ASR_MAX_RUNTIME_SEC") or "").strip()
            for key in _CONSUMED_ENV_KEYS:
                child_env.pop(key, None)
            if max_rt:
                child_env["ASR_MAX_RUNTIME_SEC"] = max_rt
            child_env["ASR_MODE"] = "setup_worker"
            child_env["ASR_ENGINE"] = engine_req
            child_env["ASR_HUB"] = hub
            child_env["ASR_USE_PUNC"] = "1" if use_punc else "0"
            child_env["ASR_USE_SPK"] = "1" if use_spk else "0"
            child_env["ASR_SETUP_DIR"] = str(setup_dir)
            child_env["ASR_MANAGED_IN_DIR"] = str(managed_in_dir)
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env["TQDM_MININTERVAL"] = "5"

            log_fh = open(log_path, "wb")
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(script_path)],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=child_env,
                    start_new_session=True,
                )
            finally:
                log_fh.close()

            _atomic_write_json(
                status_path,
                {
                    "state": "starting",
                    "step": "spawned",
                    "hub": hub,
                    "use_punc": use_punc,
                    "pid": proc.pid,
                    "progress_pct": 5.0,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            print("=== FUNASR_SETUP_STARTED ===")
            print(
                json.dumps(
                    {
                        "ok": True,
                        "pid": proc.pid,
                        "hub": hub,
                        "use_punc": use_punc,
                        "status_path": str(status_path),
                        "log_path": str(log_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return

        if mode == "setup_worker":
            def _write_setup(state: str, step: str, pct: float, extra: Optional[Dict[str, Any]] = None) -> None:
                payload: Dict[str, Any] = {
                    "state": state,
                    "step": step,
                    "pid": os.getpid(),
                    "progress_pct": pct,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                if extra:
                    payload.update(extra)
                _atomic_write_json(status_path, payload)

            try:
                _write_setup("installing", "pip_dependencies", 20.0, {"hub": hub, "use_punc": use_punc})
                ensure_dependencies()
                import torch

                use_cuda = torch.cuda.is_available()
                device = "cuda:0" if use_cuda else "cpu"
                gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
                _write_setup(
                    "downloading_models",
                    f"{hub}_download",
                    50.0,
                    {"device": device, "gpu_name": gpu_name, "hub": hub, "use_punc": use_punc},
                )
                setup_engine = resolve_engine(engine_req, load_hotwords())
                _, load_sec, cache_hit, used_hub = get_or_load_model(
                    device, hub=hub, engine=setup_engine, use_punc=use_punc, use_spk=use_spk
                )
                _write_setup(
                    "ready",
                    "completed",
                    100.0,
                    {
                        "ok": True,
                        "engine": setup_engine,
                        "hub": used_hub,
                        "use_punc": use_punc,
                        "use_spk": use_spk,
                        "device": device,
                        "gpu_name": gpu_name,
                        "model_load_sec": round(load_sec, 3),
                        "cache_hit": cache_hit,
                    },
                )
                print("=== FUNASR_SETUP_READY ===")
            except Exception as exc:
                _write_setup("failed", "error", 0.0, {"error": str(exc)})
                raise
            return

        if mode == "transcribe_status":
            t_status_path = out_dir / "transcribe_status.json"
            t_log_path = out_dir / "transcribe.log"
            data = (
                json.loads(t_status_path.read_text(encoding="utf-8-sig"))
                if t_status_path.is_file()
                else {"state": "missing"}
            )
            pid = int(data.get("pid") or 0)
            alive = _pid_is_alive(pid) if pid else False
            if data.get("state") in {"starting", "running"} and pid and not alive:
                data["state"] = "crashed_or_exited"
            data["pid_alive"] = alive
            data["log_tail"] = _tail_lines(t_log_path, 20)
            print("=== FUNASR_TRANSCRIBE_STATUS ===")
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return

        if mode == "transcribe_start":
            out_dir.mkdir(parents=True, exist_ok=True)
            _ensure_a2t_dirs(managed_in_dir)
            script_path = _resolve_script_path()
            spk_num_raw = (os.environ.get("ASR_SPK_NUM") or "").strip()
            batch_size_raw = (os.environ.get("ASR_BATCH_SIZE_S") or "").strip()
            ncpu_raw = (os.environ.get("ASR_NCPU") or "").strip()
            job_cfg: Dict[str, Any] = {
                "mode": "transcribe_worker",
                "engine": engine_req,
                "hub": hub,
                "use_punc": use_punc,
                "use_spk": use_spk,
                "input_spec": (os.environ.get("ASR_INPUT") or DEFAULT_TEST_URL).strip(),
                "out_dir": str(out_dir),
                "work_dir": str(Path(os.environ.get("ASR_WORK_DIR") or "/content/asr_work")),
                "managed_in_dir": str(managed_in_dir),
                "hotwords": load_hotwords(),
                "batch_size_s": int(batch_size_raw) if batch_size_raw else None,
                "ncpu": int(ncpu_raw) if ncpu_raw else None,
                "preset_spk_num": int(spk_num_raw) if spk_num_raw else None,
                "cleanup_work": _env_flag("ASR_CLEANUP_WORK", default=True),
                "cleanup_input": _env_flag("ASR_CLEANUP_INPUT", default=True),
                "bundle_zip": _env_flag("ASR_BUNDLE_ZIP", default=True),
            }
            cfg_file = out_dir / "transcribe_job.json"
            t_status_path = out_dir / "transcribe_status.json"
            t_log_path = out_dir / "transcribe.log"
            _atomic_write_json(cfg_file, job_cfg)
            _atomic_write_json(
                t_status_path,
                {
                    "state": "starting",
                    "progress_pct": 0.0,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            child_env = os.environ.copy()
            max_rt = (os.environ.get("ASR_MAX_RUNTIME_SEC") or "").strip()
            for key in _CONSUMED_ENV_KEYS:
                child_env.pop(key, None)
            if max_rt:
                child_env["ASR_MAX_RUNTIME_SEC"] = max_rt
            child_env["ASR_MODE"] = "transcribe_worker"
            child_env["ASR_JOB_CONFIG"] = str(cfg_file)
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env["TQDM_MININTERVAL"] = "5"

            log_fh = open(t_log_path, "wb")
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(script_path)],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=child_env,
                    start_new_session=True,
                )
            finally:
                log_fh.close()

            _atomic_write_json(
                t_status_path,
                {
                    "state": "starting",
                    "pid": proc.pid,
                    "progress_pct": 5.0,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            print("=== FUNASR_TRANSCRIBE_STARTED ===")
            print(
                json.dumps(
                    {
                        "ok": True,
                        "pid": proc.pid,
                        "status_path": str(t_status_path),
                        "log_path": str(t_log_path),
                        "out_dir": str(out_dir),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return

        if mode == "transcribe_worker":
            cfg_path = Path(os.environ["ASR_JOB_CONFIG"]).resolve()
            job_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            t_out_dir = Path(job_cfg["out_dir"])
            t_status_path = t_out_dir / "transcribe_status.json"

            def _write_t(state: str, pct: float, extra: Optional[Dict[str, Any]] = None) -> None:
                payload: Dict[str, Any] = {
                    "state": state,
                    "pid": os.getpid(),
                    "progress_pct": pct,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                if extra:
                    payload.update(extra)
                _atomic_write_json(t_status_path, payload)

            try:
                _write_t("running", 10.0, {"stage": "preparing_env"})
                try:
                    import funasr  # noqa: F401
                    import soundfile  # noqa: F401
                except ImportError:
                    _write_t("running", 12.0, {"stage": "installing_deps"})
                    ensure_dependencies()
                import torch

                use_cuda = torch.cuda.is_available()
                device = "cuda:0" if use_cuda else "cpu"
                gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
                _write_t(
                    "running",
                    18.0,
                    {"stage": "loading_models", "device": device, "gpu_name": gpu_name},
                )

                def _on_job_progress(info: Dict[str, Any]) -> None:
                    pct_val = float(info.get("progress_pct", 20.0))
                    extra_fields = {k: v for k, v in info.items() if k != "progress_pct"}
                    _write_t("running", pct_val, extra_fields)

                summary = _run_transcription_job(
                    job_cfg,
                    use_cuda=use_cuda,
                    device=device,
                    gpu_name=gpu_name,
                    torch_mod=torch,
                    on_progress=_on_job_progress,
                )
                _write_t("done", 100.0, {"ok": True, "stage": "completed", "eta_sec": 0.0, "summary": summary})
                print("=== FUNASR_SUMMARY ===")
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            except Exception as exc:
                _write_t("failed", 0.0, {"stage": "failed", "error": str(exc)})
                raise
            return

        if mode == "transcribe":
            try:
                import funasr  # noqa: F401
                import soundfile  # noqa: F401
            except ImportError:
                ensure_dependencies()
        else:
            ensure_dependencies()

        import torch

        use_cuda = torch.cuda.is_available()
        device = "cuda:0" if use_cuda else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

        if mode == "setup":
            _ensure_a2t_dirs(managed_in_dir)
            setup_engine = resolve_engine(engine_req, load_hotwords())
            _, load_sec, cache_hit, used_hub = get_or_load_model(
                device, hub=hub, engine=setup_engine, use_punc=use_punc, use_spk=use_spk
            )
            setup_summary = {
                "ok": True,
                "mode": mode,
                "engine": setup_engine,
                "hub": used_hub,
                "use_punc": use_punc,
                "use_spk": use_spk,
                "device": device,
                "gpu_name": gpu_name,
                "model_load_sec": round(load_sec, 3),
                "cache_hit": cache_hit,
            }
            print("=== FUNASR_SETUP_READY ===")
            print(json.dumps(setup_summary, ensure_ascii=False, indent=2))
            return

        spk_num_raw = (os.environ.get("ASR_SPK_NUM") or "").strip()
        batch_size_raw = (os.environ.get("ASR_BATCH_SIZE_S") or "").strip()
        ncpu_raw = (os.environ.get("ASR_NCPU") or "").strip()
        sync_cfg: Dict[str, Any] = {
            "mode": mode,
            "engine": engine_req,
            "hub": hub,
            "use_punc": use_punc,
            "use_spk": use_spk,
            "input_spec": (os.environ.get("ASR_INPUT") or DEFAULT_TEST_URL).strip(),
            "out_dir": str(out_dir),
            "work_dir": str(Path(os.environ.get("ASR_WORK_DIR") or "/content/asr_work")),
            "managed_in_dir": str(managed_in_dir),
            "hotwords": load_hotwords(),
            "batch_size_s": int(batch_size_raw) if batch_size_raw else None,
            "ncpu": int(ncpu_raw) if ncpu_raw else None,
            "preset_spk_num": int(spk_num_raw) if spk_num_raw else None,
            "cleanup_work": _env_flag("ASR_CLEANUP_WORK", default=True),
            "cleanup_input": _env_flag("ASR_CLEANUP_INPUT", default=True),
            "bundle_zip": _env_flag("ASR_BUNDLE_ZIP", default=True),
        }
        summary = _run_transcription_job(
            sync_cfg,
            use_cuda=use_cuda,
            device=device,
            gpu_name=gpu_name,
            torch_mod=torch,
        )
        print("=== FUNASR_SUMMARY ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if wd_timer is not None:
            wd_timer.cancel()
        for key in _CONSUMED_ENV_KEYS:
            os.environ.pop(key, None)


if __name__ == "__main__":
    main()
