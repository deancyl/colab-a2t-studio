"""Ultra-fast pure-ONNX Sherpa-ONNX (SenseVoice-Small INT8 + Silero-VAD + zero-token Speaker Diarization)
meeting ASR pipeline for Google Colab Free CPU.

Environment variables (100% contract-aligned with funasr_transcribe.py):
    ASR_MODE           Execution mode: 'full' (default), 'setup', 'setup_start', 'setup_status',
                       'setup_worker', 'transcribe', 'transcribe_start', 'transcribe_status',
                       or 'transcribe_worker'.
    ASR_USE_SPK        '1' (default) enables zero-token pyannote-seg + 3dspeaker diarization; '0' skips it.
    ASR_SETUP_DIR      Directory for async setup status.json and setup.log (default: /content/a2t_setup_sherpa).
    ASR_SCRIPT_PATH    Remote script path used by async *_start (default: /content/a2t_bin/sherpa_transcribe.py).
    ASR_JOB_CONFIG     Internal path to JSON config for async transcribe_worker.
    ASR_INPUT          Single audio/video path, HTTP(S) URL, .zip archive, directory path, or comma/newline-separated
                       list of paths.
    ASR_OUT_DIR        Output directory for transcript.{txt,md,srt,json} and transcript_bundle.zip.
    ASR_WORK_DIR       Temporary work directory (default: /content/asr_work_sherpa).
    ASR_MANAGED_IN_DIR Managed upload root safe for auto-cleanup (default: /content/a2t_in).
    ASR_HOTWORDS_B64   Base64-encoded UTF-8 newline-delimited hotwords (preferred; preserves multi-word phrases).
    ASR_HOTWORDS       Space- or newline-separated hotword list (optional, legacy fallback).
    ASR_HOTWORDS_FILE  Path to a UTF-8 hotwords file (optional).
    ASR_SPK_NUM        Optional integer speaker count hint (num_clusters).
    ASR_NCPU           CPU thread count (default: os.cpu_count() or 2).
    ASR_SHERPA_MODEL_DIR Local cache root for ONNX models (default: /content/a2t_models/sherpa).
    ASR_SHERPA_CLUSTER_THRESHOLD Fast clustering threshold when ASR_SPK_NUM is unset (default: 0.5).
    ASR_CLEANUP_WORK   '1' (default) deletes temporary normalized_16k.wav after each run.
    ASR_CLEANUP_INPUT  '1' (default) deletes source audio files inside ASR_MANAGED_IN_DIR after success.
    ASR_BUNDLE_ZIP     '1' (default) bundles generated outputs into transcript_bundle.zip.
    ASR_MAX_RUNTIME_SEC Optional watchdog max runtime seconds.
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
import tarfile
import threading
import time
import urllib.request
import uuid
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ENGINE_NAME = "sherpa-sensevoice"
DEFAULT_TEST_URL = "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/vad_example.wav"
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")
STRONG_END_PUNCT = ("。", "！", "？", "!", "?")

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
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

# Zero-token public ONNX model URLs (GitHub Releases primary + HuggingFace public mirror fallback)
MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "sensevoice": {
        "kind": "tar.bz2",
        "dir_name": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        "required_files": ["tokens.txt"],
        "model_candidates": ["model.int8.onnx", "model.onnx"],
        "urls": [
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
            "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
        ],
    },
    "silero_vad": {
        "kind": "file",
        "filename": "silero_vad.onnx",
        "urls": [
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
            "https://huggingface.co/csukuangfj/sherpa-onnx-silero-vad/resolve/main/silero_vad.onnx",
        ],
    },
    "pyannote_seg": {
        "kind": "tar.bz2",
        "dir_name": "sherpa-onnx-pyannote-segmentation-3-0",
        "required_files": ["model.onnx"],
        "model_candidates": ["model.onnx", "model.int8.onnx"],
        "urls": [
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
            "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        ],
    },
    "speaker_emb": {
        "kind": "file",
        "filename": "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        "urls": [
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
            "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        ],
    },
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
    "ASR_SHERPA_MODEL_DIR",
    "ASR_SHERPA_CLUSTER_THRESHOLD",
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
    return cleaned[-max_lines:]


def _ensure_a2t_dirs(managed_in_dir: Path) -> None:
    if os.name != "nt" or os.environ.get("ASR_MANAGED_IN_DIR"):
        with contextlib.suppress(OSError):
            managed_in_dir.mkdir(parents=True, exist_ok=True)
            if os.name != "nt":
                Path("/content/a2t_out").mkdir(parents=True, exist_ok=True)


def _start_watchdog_timer(env_name: str) -> Optional[threading.Timer]:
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
    """Install lightweight ONNX dependencies (sherpa-onnx, soundfile, numpy) without touching torch."""
    missing: List[str] = []
    for mod, pkg in (
        ("sherpa_onnx", "sherpa-onnx"),
        ("soundfile", "soundfile"),
        ("numpy", "numpy"),
    ):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"[setup] Installing lightweight ONNX packages (never touching torch): {missing}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *missing],
            timeout=240,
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
    """Load deduplicated hotwords prioritizing ASR_HOTWORDS_B64 (preserves multi-word phrases)."""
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
    entries = load_hotwords_list()
    if not entries:
        return ""
    if any(any(ch.isspace() for ch in item) for item in entries):
        return "\n".join(entries)
    return " ".join(entries)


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
) -> Tuple[List[str], bool]:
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
    zip_path = out_dir / "transcript_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(out_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() != ".zip":
                zf.write(file_path, arcname=file_path.relative_to(out_dir).as_posix())
    return zip_path


def _cleanup_managed_input(input_item: str, managed_in_dir: Path) -> None:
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


def prepare_audio(input_spec: str, work_dir: Path) -> Tuple[Path, float]:
    """Download URL if needed and normalize audio to 16kHz mono PCM WAV via ffmpeg."""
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
        proc = subprocess.run(cmd, capture_output=True, timeout=600)
        if proc.returncode != 0:
            stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg normalization failed:\n{stderr_txt}")
    else:
        wav_path = raw_path

    info = sf.info(str(wav_path))
    duration_sec = float(info.duration) if info.duration else 0.0
    return wav_path, duration_sec


def _download_with_fallback(urls: Sequence[str], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    last_exc: Optional[Exception] = None
    for url in urls:
        try:
            print(f"[sherpa] Downloading {url} -> {dest}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "colab-a2t-sherpa/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
            if tmp_path.stat().st_size <= 0:
                raise RuntimeError(f"Downloaded empty file from {url}")
            os.replace(tmp_path, dest)
            return dest
        except Exception as exc:
            last_exc = exc
            print(f"[sherpa] Download failed from {url}: {exc}", flush=True)
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()
    raise RuntimeError(f"All model download URLs failed for {dest.name}: {last_exc}")


def _safe_extract_tar_bz2(archive_path: Path, target_root: Path) -> None:
    base_dir = target_root.resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:bz2") as tf:
        for member in tf.getmembers():
            member_path = (base_dir / member.name).resolve()
            if not member_path.is_relative_to(base_dir):
                raise ValueError(f"Unsafe tar entry path traversal blocked: {member.name}")
            if member.isdir():
                member_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                member_path.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is not None:
                    with src_fh, open(member_path, "wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh)


def ensure_sherpa_models(model_dir: Path, *, use_spk: bool = True) -> Dict[str, Path]:
    """Download (if not cached) and return paths to all required Sherpa-ONNX model files."""
    model_dir.mkdir(parents=True, exist_ok=True)
    resolved: Dict[str, Path] = {}

    # 1. SenseVoice-Small INT8
    sv_spec = MODEL_SPECS["sensevoice"]
    sv_dir = model_dir / sv_spec["dir_name"]
    sv_model = next((sv_dir / f for f in sv_spec["model_candidates"] if (sv_dir / f).is_file()), None)
    sv_tokens = sv_dir / "tokens.txt"
    if sv_model is None or not sv_tokens.is_file():
        archive = model_dir / f"{sv_spec['dir_name']}.tar.bz2"
        _download_with_fallback(sv_spec["urls"], archive)
        _safe_extract_tar_bz2(archive, model_dir)
        with contextlib.suppress(OSError):
            archive.unlink()
        sv_model = next((sv_dir / f for f in sv_spec["model_candidates"] if (sv_dir / f).is_file()), None)
    if sv_model is None or not sv_tokens.is_file():
        raise FileNotFoundError(f"SenseVoice model files missing under {sv_dir}")
    resolved["asr_model"] = sv_model
    resolved["asr_tokens"] = sv_tokens

    # 2. Silero-VAD
    vad_spec = MODEL_SPECS["silero_vad"]
    vad_path = model_dir / vad_spec["filename"]
    if not vad_path.is_file() or vad_path.stat().st_size == 0:
        _download_with_fallback(vad_spec["urls"], vad_path)
    resolved["vad_model"] = vad_path

    # 3. Zero-token Speaker Diarization (optional)
    if use_spk:
        seg_spec = MODEL_SPECS["pyannote_seg"]
        seg_dir = model_dir / seg_spec["dir_name"]
        seg_model = next((seg_dir / f for f in seg_spec["model_candidates"] if (seg_dir / f).is_file()), None)
        if seg_model is None:
            archive = model_dir / f"{seg_spec['dir_name']}.tar.bz2"
            _download_with_fallback(seg_spec["urls"], archive)
            _safe_extract_tar_bz2(archive, model_dir)
            with contextlib.suppress(OSError):
                archive.unlink()
            seg_model = next((seg_dir / f for f in seg_spec["model_candidates"] if (seg_dir / f).is_file()), None)
        if seg_model is None:
            raise FileNotFoundError(f"Pyannote segmentation ONNX missing under {seg_dir}")
        resolved["spk_seg_model"] = seg_model

        emb_spec = MODEL_SPECS["speaker_emb"]
        emb_path = model_dir / emb_spec["filename"]
        if not emb_path.is_file() or emb_path.stat().st_size == 0:
            _download_with_fallback(emb_spec["urls"], emb_path)
        resolved["spk_emb_model"] = emb_path

    return resolved


def clean_sensevoice_text(raw_text: str) -> str:
    """Strip SenseVoice control tokens like <|zh|><|NEUTRAL|><|Speech|><|withitn|>."""
    cleaned = SENSEVOICE_TAG_RE.sub("", raw_text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def assign_speakers_by_overlap(
    asr_segments: Sequence[Dict[str, Any]],
    diar_segments: Sequence[Dict[str, Any]],
    *,
    nearest_fallback_ms: int = 2000,
) -> List[Dict[str, Any]]:
    """Assign speaker IDs to ASR segments via maximum time-overlap voting (with nearest fallback)."""
    result: List[Dict[str, Any]] = []
    if not diar_segments:
        for idx, seg in enumerate(asr_segments, start=1):
            result.append(
                {
                    "index": idx,
                    "spk": str(seg.get("spk") or "0"),
                    "start_ms": int(seg.get("start_ms") or 0),
                    "end_ms": int(seg.get("end_ms") or 0),
                    "text": str(seg.get("text") or "").strip(),
                }
            )
        return result

    norm_diar = [
        (
            int(d.get("start_ms") or 0),
            int(d.get("end_ms") or 0),
            str(d.get("spk") if d.get("spk") is not None else "0"),
        )
        for d in diar_segments
    ]

    for idx, seg in enumerate(asr_segments, start=1):
        s_start = int(seg.get("start_ms") or 0)
        s_end = max(s_start, int(seg.get("end_ms") or s_start))
        overlap_by_spk: Dict[str, int] = {}
        for d_start, d_end, d_spk in norm_diar:
            ov = min(s_end, d_end) - max(s_start, d_start)
            if ov > 0:
                overlap_by_spk[d_spk] = overlap_by_spk.get(d_spk, 0) + ov

        if overlap_by_spk:
            best_spk = max(overlap_by_spk.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            mid = (s_start + s_end) / 2.0
            best_spk = "0"
            best_dist = float("inf")
            for d_start, d_end, d_spk in norm_diar:
                if d_start <= mid <= d_end:
                    dist = 0.0
                else:
                    dist = min(abs(mid - d_start), abs(mid - d_end))
                if dist < best_dist:
                    best_dist = dist
                    best_spk = d_spk
            if best_dist > float(nearest_fallback_ms):
                best_spk = "0"

        result.append(
            {
                "index": idx,
                "spk": best_spk,
                "start_ms": s_start,
                "end_ms": s_end,
                "text": str(seg.get("text") or "").strip(),
            }
        )
    return result


def merge_short_sentences(
    sentences: Sequence[Dict[str, Any]],
    *,
    max_gap_ms: int = 1000,
    short_text_len: int = 15,
    max_merged_chars: int = 65,
    max_merged_duration_ms: int = 18000,
) -> List[Dict[str, Any]]:
    """Merge consecutive short utterances from the same speaker into readable sentences."""
    merged: List[Dict[str, Any]] = []
    for raw in sentences:
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        spk = str(raw.get("spk") if raw.get("spk") is not None else "0")
        start_ms = int(raw.get("start_ms") or 0)
        end_ms = max(start_ms, int(raw.get("end_ms") or start_ms))

        if merged:
            prev = merged[-1]
            gap_ms = start_ms - prev["end_ms"]
            combined_dur = max(prev["end_ms"], end_ms) - prev["start_ms"]
            prev_text = prev["text"]
            need_space = (
                bool(prev_text)
                and bool(text)
                and prev_text[-1].isascii()
                and prev_text[-1].isalnum()
                and text[0].isascii()
                and text[0].isalnum()
            )
            sep = " " if need_space else ""
            combined_len = len(prev_text) + len(sep) + len(text)
            prev_ends_strong = prev_text.endswith(STRONG_END_PUNCT)

            if (
                prev["spk"] == spk
                and 0 <= gap_ms <= max_gap_ms
                and combined_dur <= max_merged_duration_ms
                and combined_len <= max_merged_chars
                and (not prev_ends_strong or len(prev_text) < short_text_len)
            ):
                prev["end_ms"] = max(prev["end_ms"], end_ms)
                prev["text"] = f"{prev_text}{sep}{text}"
                continue

        merged.append(
            {
                "index": len(merged) + 1,
                "spk": spk,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": text,
            }
        )

    for idx, item in enumerate(merged, start=1):
        item["index"] = idx
    return merged


def export_outputs(
    *,
    out_dir: Path,
    sentences: List[Dict[str, Any]],
    full_text: str,
    meta: Dict[str, Any],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    txt_path = out_dir / "transcript.txt"
    txt_lines = [s["text"] for s in sentences] if sentences else ([full_text] if full_text else [])
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    srt_path = out_dir / "transcript.srt"
    srt_blocks: List[str] = []
    for idx, s in enumerate(sentences, start=1):
        start_str = format_srt_time(s["start_ms"])
        end_str = format_srt_time(max(s["end_ms"], s["start_ms"] + 500))
        srt_blocks.append(f"{idx}\n{start_str} --> {end_str}\n[说话人 {s['spk']}] {s['text']}\n")
    srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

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
        f"# 语音转写与说话人分离结果 ({meta.get('engine', ENGINE_NAME)})",
        "",
        f"- **设备**：`{meta['gpu_name']}` (`{meta['device']}`)",
        f"- **音频时长**：{meta['audio_duration_sec']:.2f}s | **推理耗时**：{meta['inference_sec']:.2f}s | **RTF**：{meta['rtf']:.4f}",
        f"- **识别句数**：{len(sentences)} | **说话人数**：{meta['speaker_count']}",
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

    json_path = out_dir / "transcript.json"
    payload = {
        "engine": meta.get("engine", ENGINE_NAME),
        "device": meta.get("device", "cpu"),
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
    raw = explicit if explicit not in (None, "") else (os.environ.get("ASR_NCPU") or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    return max(1, int(os.cpu_count() or 2))


def _load_sherpa_bundle(
    model_dir: Path,
    *,
    ncpu: int,
    use_spk: bool,
    preset_spk_num: Optional[int] = None,
    cluster_threshold: float = 0.5,
) -> Tuple[Dict[str, Any], float, bool]:
    """Load and cache SenseVoice recognizer, Silero-VAD config, and optional speaker diarizer."""
    import sherpa_onnx  # type: ignore[import-not-found]

    main_mod = sys.modules.get("__main__")
    cache = getattr(main_mod, "_COLAB_A2T_SHERPA_CACHE", None) if main_mod is not None else None
    if (
        isinstance(cache, dict)
        and cache.get("model_dir") == str(model_dir)
        and cache.get("ncpu") == ncpu
        and cache.get("use_spk") == use_spk
        and cache.get("preset_spk_num") == preset_spk_num
        and cache.get("cluster_threshold") == cluster_threshold
        and cache.get("bundle") is not None
    ):
        print(f"[sherpa] Reusing warm cached Sherpa-ONNX models (ncpu={ncpu}, use_spk={use_spk})", flush=True)
        return cache["bundle"], 0.0, True

    t0 = time.perf_counter()
    paths = ensure_sherpa_models(model_dir, use_spk=use_spk)

    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(paths["asr_model"]),
        tokens=str(paths["asr_tokens"]),
        num_threads=ncpu,
        use_itn=True,
        debug=False,
        provider="cpu",
    )

    vad_config = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=str(paths["vad_model"]),
            threshold=0.5,
            min_silence_duration=0.4,
            min_speech_duration=0.25,
            max_speech_duration=25.0,
            window_size=512,
        ),
        sample_rate=16000,
        num_threads=ncpu,
        provider="cpu",
        debug=False,
    )

    diarizer = None
    if use_spk:
        sd_config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=str(paths["spk_seg_model"]),
                ),
                num_threads=ncpu,
                provider="cpu",
                debug=False,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(paths["spk_emb_model"]),
                num_threads=ncpu,
                provider="cpu",
                debug=False,
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=int(preset_spk_num) if preset_spk_num and preset_spk_num > 0 else -1,
                threshold=float(cluster_threshold),
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not sd_config.validate():
            raise RuntimeError("Invalid Sherpa-ONNX OfflineSpeakerDiarizationConfig")
        diarizer = sherpa_onnx.OfflineSpeakerDiarization(sd_config)

    bundle = {
        "recognizer": recognizer,
        "vad_config": vad_config,
        "diarizer": diarizer,
        "paths": {k: str(v) for k, v in paths.items()},
    }
    load_sec = time.perf_counter() - t0
    if main_mod is not None:
        setattr(
            main_mod,
            "_COLAB_A2T_SHERPA_CACHE",
            {
                "model_dir": str(model_dir),
                "ncpu": ncpu,
                "use_spk": use_spk,
                "preset_spk_num": preset_spk_num,
                "cluster_threshold": cluster_threshold,
                "bundle": bundle,
            },
        )
    return bundle, load_sec, False


def _run_vad_and_asr(samples: Any, sample_rate: int, bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
    import numpy as np
    import sherpa_onnx  # type: ignore[import-not-found]

    vad = sherpa_onnx.VoiceActivityDetector(bundle["vad_config"], buffer_size_in_seconds=100)
    window_size = 512
    total_samples = len(samples)
    offset = 0
    raw_chunks: List[Tuple[int, int, Any]] = []

    while offset < total_samples:
        chunk = samples[offset : offset + window_size]
        if len(chunk) < window_size:
            chunk = np.pad(chunk, (0, window_size - len(chunk)), mode="constant")
        vad.accept_waveform(chunk)
        offset += window_size
        while not vad.empty():
            seg = vad.front
            seg_samples = np.asarray(seg.samples, dtype=np.float32)
            start_ms = int(round(seg.start * 1000.0 / sample_rate))
            end_ms = start_ms + int(round(len(seg_samples) * 1000.0 / sample_rate))
            raw_chunks.append((start_ms, end_ms, seg_samples))
            vad.pop()

    vad.flush()
    while not vad.empty():
        seg = vad.front
        seg_samples = np.asarray(seg.samples, dtype=np.float32)
        start_ms = int(round(seg.start * 1000.0 / sample_rate))
        end_ms = start_ms + int(round(len(seg_samples) * 1000.0 / sample_rate))
        raw_chunks.append((start_ms, end_ms, seg_samples))
        vad.pop()

    if not raw_chunks and total_samples > 0:
        max_len = sample_rate * 25
        for pos in range(0, total_samples, max_len):
            part = samples[pos : pos + max_len]
            s_ms = int(round(pos * 1000.0 / sample_rate))
            e_ms = int(round((pos + len(part)) * 1000.0 / sample_rate))
            raw_chunks.append((s_ms, e_ms, part))

    recognizer = bundle["recognizer"]
    asr_segments: List[Dict[str, Any]] = []
    for start_ms, end_ms, seg_samples in raw_chunks:
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, seg_samples)
        recognizer.decode_stream(stream)
        text = clean_sensevoice_text(getattr(stream.result, "text", ""))
        if not text:
            continue
        asr_segments.append(
            {
                "start_ms": start_ms,
                "end_ms": max(end_ms, start_ms + 200),
                "text": text,
                "spk": "0",
            }
        )
    return asr_segments


def _transcribe_single(
    *,
    input_spec: str,
    out_dir: Path,
    work_dir: Path,
    mode: str,
    ncpu: int,
    hotwords: str,
    preset_spk_num: Optional[int],
    use_spk: bool,
    model_dir: Path,
    cluster_threshold: float,
    cleanup_work: bool,
    cleanup_input: bool,
    managed_in_dir: Path,
) -> Dict[str, Any]:
    import numpy as np
    import soundfile as sf

    wav_path, audio_duration_sec = prepare_audio(input_spec, work_dir)
    print(f"[sherpa] Device=cpu (ncpu={ncpu}), audio={wav_path} ({audio_duration_sec:.2f}s)", flush=True)

    try:
        bundle, load_sec, cache_hit = _load_sherpa_bundle(
            model_dir,
            ncpu=ncpu,
            use_spk=use_spk,
            preset_spk_num=preset_spk_num,
            cluster_threshold=cluster_threshold,
        )

        samples, sr = sf.read(str(wav_path), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1).astype(np.float32)
        if sr != 16000:
            raise RuntimeError(f"Expected 16kHz WAV after ffmpeg normalization, got {sr}Hz")

        infer_t0 = time.perf_counter()
        asr_segments = _run_vad_and_asr(samples, sr, bundle)

        diar_segments: List[Dict[str, Any]] = []
        if use_spk and bundle.get("diarizer") is not None and len(samples) > 0:
            diar_raw = bundle["diarizer"].process(samples).sort_by_start_time()
            for seg in diar_raw:
                diar_segments.append(
                    {
                        "start_ms": int(round(float(seg.start) * 1000.0)),
                        "end_ms": int(round(float(seg.end) * 1000.0)),
                        "spk": str(seg.speaker),
                    }
                )

        attributed = assign_speakers_by_overlap(asr_segments, diar_segments)
        sentences = merge_short_sentences(attributed)
        infer_sec = time.perf_counter() - infer_t0

        full_text = " ".join(s["text"] for s in sentences).strip()
        speakers = sorted({s["spk"] for s in sentences})
        rtf = (infer_sec / audio_duration_sec) if audio_duration_sec > 0 else 0.0

        meta: Dict[str, Any] = {
            "engine": ENGINE_NAME,
            "mode": mode,
            "use_punc": True,
            "use_spk": use_spk,
            "model_cache_hit": cache_hit,
            "input": input_spec,
            "device": "cpu",
            "gpu_name": "CPU (ONNX)",
            "ncpu": ncpu,
            "audio_duration_sec": round(audio_duration_sec, 3),
            "model_load_sec": round(load_sec, 3),
            "inference_sec": round(infer_sec, 3),
            "rtf": round(rtf, 4),
            "peak_vram_mb": 0.0,
            "speaker_count": len(speakers),
            "speakers": speakers,
            "sentence_count": len(sentences),
            "hotwords": hotwords,
        }

        paths = export_outputs(
            out_dir=out_dir,
            sentences=sentences,
            full_text=full_text,
            meta=meta,
        )
        if cleanup_input:
            _cleanup_managed_input(input_spec, managed_in_dir)
    finally:
        if cleanup_work:
            temp_wav = work_dir / "normalized_16k.wav"
            with contextlib.suppress(OSError):
                if temp_wav.exists():
                    temp_wav.unlink()
            for raw_tmp in work_dir.glob("raw_input*"):
                with contextlib.suppress(OSError):
                    if raw_tmp.is_file():
                        raw_tmp.unlink()

    return {
        "meta": meta,
        "outputs": paths,
        "sentences": sentences,
    }


def _resolve_script_path(wait_sec: float = 5.0) -> Path:
    script_spec = (os.environ.get("ASR_SCRIPT_PATH") or "/content/a2t_bin/sherpa_transcribe.py").strip()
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
            f"Remote script not found at {script_path}. Upload sherpa_transcribe.py first."
        )
    return script_path


def _run_transcription_job(
    cfg: Dict[str, Any],
    *,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    mode = str(cfg.get("mode") or "transcribe")
    input_spec = str(cfg.get("input_spec") or DEFAULT_TEST_URL).strip()
    out_dir = Path(cfg.get("out_dir") or "/content/asr_out")
    work_dir = Path(cfg.get("work_dir") or "/content/asr_work_sherpa")
    managed_in_dir = Path(cfg.get("managed_in_dir") or "/content/a2t_in")
    model_dir = Path(cfg.get("model_dir") or "/content/a2t_models/sherpa")
    hotwords = str(cfg.get("hotwords") or "")
    ncpu = _resolve_ncpu(cfg.get("ncpu"))
    preset_spk_num = cfg.get("preset_spk_num")
    cluster_threshold = float(cfg.get("cluster_threshold") or 0.5)
    cleanup_work = bool(cfg.get("cleanup_work", True))
    cleanup_input = bool(cfg.get("cleanup_input", True))
    bundle_zip = bool(cfg.get("bundle_zip", True))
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
    default_rtf = 0.08 if not use_spk else 0.14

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
            "engine": ENGINE_NAME,
            "device": "cpu",
            "gpu_name": "CPU (ONNX)",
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
                ncpu=ncpu,
                hotwords=hotwords,
                preset_spk_num=preset_spk_num,
                use_spk=use_spk,
                model_dir=model_dir,
                cluster_threshold=cluster_threshold,
                cleanup_work=cleanup_work,
                cleanup_input=cleanup_input and not input_is_zip,
                managed_in_dir=managed_in_dir,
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
                paths["zip"] = str(create_bundle_zip(out_dir))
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
            cur_rtf = (completed_infer_sec / completed_audio_sec) if completed_audio_sec > 0 else default_rtf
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
                ncpu=ncpu,
                hotwords=hotwords,
                preset_spk_num=preset_spk_num,
                use_spk=use_spk,
                model_dir=model_dir,
                cluster_threshold=cluster_threshold,
                cleanup_work=cleanup_work,
                cleanup_input=cleanup_input and not input_is_zip,
                managed_in_dir=managed_in_dir,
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
            post_rtf = (completed_infer_sec / completed_audio_sec) if completed_audio_sec > 0 else default_rtf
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
            "engine": ENGINE_NAME,
            "mode": mode,
            "count": len(items_summary),
            "items": items_summary,
        }
        batch_summary_path.write_text(
            json.dumps(batch_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        batch_outputs: Dict[str, Any] = {"batch_summary": str(batch_summary_path)}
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


def _spawn_detached(cmd: List[str], log_path: Path, env: Dict[str, str]) -> subprocess.Popen[Any]:
    log_fh = open(log_path, "wb")
    try:
        kwargs: Dict[str, Any] = {
            "stdout": log_fh,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "env": env,
        }
        if os.name == "nt":
            kwargs["creationflags"] = 0x08000008
        else:
            kwargs["start_new_session"] = True
        return subprocess.Popen(cmd, **kwargs)
    finally:
        log_fh.close()


def main() -> None:
    wd_timer: Optional[threading.Timer] = None
    try:
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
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
            raise ValueError(f"Unsupported ASR_MODE: {mode!r}. Expected one of {sorted(valid_modes)}.")

        use_spk = _env_flag("ASR_USE_SPK", default=True)
        setup_dir = Path(os.environ.get("ASR_SETUP_DIR") or "/content/a2t_setup_sherpa")
        status_path = setup_dir / "status.json"
        log_path = setup_dir / "setup.log"
        managed_in_dir = Path(os.environ.get("ASR_MANAGED_IN_DIR") or "/content/a2t_in")
        out_dir = Path(os.environ.get("ASR_OUT_DIR") or "/content/asr_out")
        model_dir = Path(os.environ.get("ASR_SHERPA_MODEL_DIR") or "/content/a2t_models/sherpa")
        cluster_threshold = float((os.environ.get("ASR_SHERPA_CLUSTER_THRESHOLD") or "0.5").strip() or "0.5")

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
                    "engine": ENGINE_NAME,
                    "use_spk": use_spk,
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
            child_env["ASR_USE_SPK"] = "1" if use_spk else "0"
            child_env["ASR_SETUP_DIR"] = str(setup_dir)
            child_env["ASR_MANAGED_IN_DIR"] = str(managed_in_dir)
            child_env["ASR_SHERPA_MODEL_DIR"] = str(model_dir)
            child_env["PYTHONUNBUFFERED"] = "1"

            proc = _spawn_detached([sys.executable, str(script_path)], log_path, child_env)
            _atomic_write_json(
                status_path,
                {
                    "state": "starting",
                    "step": "spawned",
                    "engine": ENGINE_NAME,
                    "use_spk": use_spk,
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
                        "engine": ENGINE_NAME,
                        "pid": proc.pid,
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
                    "engine": ENGINE_NAME,
                    "pid": os.getpid(),
                    "progress_pct": pct,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                if extra:
                    payload.update(extra)
                _atomic_write_json(status_path, payload)

            try:
                _write_setup("installing", "pip_dependencies", 20.0, {"use_spk": use_spk})
                ensure_dependencies()
                ncpu = _resolve_ncpu()
                _write_setup(
                    "downloading_models",
                    "onnx_download",
                    50.0,
                    {"device": "cpu", "gpu_name": "CPU (ONNX)", "ncpu": ncpu, "use_spk": use_spk},
                )
                _, load_sec, cache_hit = _load_sherpa_bundle(
                    model_dir,
                    ncpu=ncpu,
                    use_spk=use_spk,
                    cluster_threshold=cluster_threshold,
                )
                _write_setup(
                    "ready",
                    "completed",
                    100.0,
                    {
                        "ok": True,
                        "use_spk": use_spk,
                        "device": "cpu",
                        "gpu_name": "CPU (ONNX)",
                        "ncpu": ncpu,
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
            ncpu_raw = (os.environ.get("ASR_NCPU") or "").strip()
            job_cfg: Dict[str, Any] = {
                "mode": "transcribe_worker",
                "engine": ENGINE_NAME,
                "use_spk": use_spk,
                "input_spec": (os.environ.get("ASR_INPUT") or DEFAULT_TEST_URL).strip(),
                "out_dir": str(out_dir),
                "work_dir": str(Path(os.environ.get("ASR_WORK_DIR") or "/content/asr_work_sherpa")),
                "managed_in_dir": str(managed_in_dir),
                "model_dir": str(model_dir),
                "cluster_threshold": cluster_threshold,
                "hotwords": load_hotwords(),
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
                    "engine": ENGINE_NAME,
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

            proc = _spawn_detached([sys.executable, str(script_path)], t_log_path, child_env)
            _atomic_write_json(
                t_status_path,
                {
                    "state": "starting",
                    "engine": ENGINE_NAME,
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
                        "engine": ENGINE_NAME,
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
                    "engine": ENGINE_NAME,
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
                    import numpy  # noqa: F401
                    import sherpa_onnx  # noqa: F401
                    import soundfile  # noqa: F401
                except ImportError:
                    _write_t("running", 12.0, {"stage": "installing_deps"})
                    ensure_dependencies()

                _write_t(
                    "running",
                    18.0,
                    {"stage": "loading_models", "device": "cpu", "gpu_name": "CPU (ONNX)"},
                )

                def _on_job_progress(info: Dict[str, Any]) -> None:
                    pct_val = float(info.get("progress_pct", 20.0))
                    extra_fields = {k: v for k, v in info.items() if k != "progress_pct"}
                    _write_t("running", pct_val, extra_fields)

                summary = _run_transcription_job(job_cfg, on_progress=_on_job_progress)
                _write_t("done", 100.0, {"ok": True, "stage": "completed", "eta_sec": 0.0, "summary": summary})
                print("=== FUNASR_SUMMARY ===")
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            except Exception as exc:
                _write_t("failed", 0.0, {"stage": "failed", "error": str(exc)})
                raise
            return

        if mode == "transcribe":
            try:
                import numpy  # noqa: F401
                import sherpa_onnx  # noqa: F401
                import soundfile  # noqa: F401
            except ImportError:
                ensure_dependencies()
        else:
            ensure_dependencies()

        if mode == "setup":
            _ensure_a2t_dirs(managed_in_dir)
            ncpu = _resolve_ncpu()
            _, load_sec, cache_hit = _load_sherpa_bundle(
                model_dir,
                ncpu=ncpu,
                use_spk=use_spk,
                cluster_threshold=cluster_threshold,
            )
            setup_summary = {
                "ok": True,
                "engine": ENGINE_NAME,
                "mode": mode,
                "use_spk": use_spk,
                "device": "cpu",
                "gpu_name": "CPU (ONNX)",
                "ncpu": ncpu,
                "model_load_sec": round(load_sec, 3),
                "cache_hit": cache_hit,
            }
            print("=== FUNASR_SETUP_READY ===")
            print(json.dumps(setup_summary, ensure_ascii=False, indent=2))
            return

        spk_num_raw = (os.environ.get("ASR_SPK_NUM") or "").strip()
        ncpu_raw = (os.environ.get("ASR_NCPU") or "").strip()
        sync_cfg: Dict[str, Any] = {
            "mode": mode,
            "engine": ENGINE_NAME,
            "use_spk": use_spk,
            "input_spec": (os.environ.get("ASR_INPUT") or DEFAULT_TEST_URL).strip(),
            "out_dir": str(out_dir),
            "work_dir": str(Path(os.environ.get("ASR_WORK_DIR") or "/content/asr_work_sherpa")),
            "managed_in_dir": str(managed_in_dir),
            "model_dir": str(model_dir),
            "cluster_threshold": cluster_threshold,
            "hotwords": load_hotwords(),
            "ncpu": int(ncpu_raw) if ncpu_raw else None,
            "preset_spk_num": int(spk_num_raw) if spk_num_raw else None,
            "cleanup_work": _env_flag("ASR_CLEANUP_WORK", default=True),
            "cleanup_input": _env_flag("ASR_CLEANUP_INPUT", default=True),
            "bundle_zip": _env_flag("ASR_BUNDLE_ZIP", default=True),
        }
        summary = _run_transcription_job(sync_cfg)
        print("=== FUNASR_SUMMARY ===")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if wd_timer is not None:
            wd_timer.cancel()
        for key in _CONSUMED_ENV_KEYS:
            os.environ.pop(key, None)


if __name__ == "__main__":
    main()
