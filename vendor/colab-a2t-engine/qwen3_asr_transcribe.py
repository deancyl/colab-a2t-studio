"""Qwen3-ASR (1.7B / 0.6B) + Qwen3-ForcedAligner-0.6B + Pre-VAD + optional zero-token Sherpa-ONNX
speaker diarization flagship experimental ASR pipeline for Google Colab T4 / Pro GPU.

T4 / SM<80 safeguards:
    - Detects CUDA compute capability (SM < 80 such as T4 SM75) and forces torch.float16 + native
      PyTorch SDPA (attn_implementation="sdpa"); NEVER installs flash-attn and NEVER overwrites torch.
    - Uses lightweight Silero-VAD (with pure-numpy RMS energy fallback) to slice audio into 25-28s
      chunks before autoregressive decoding to prevent long-audio hallucination/repetition.
    - Injects hotwords from ASR_HOTWORDS_B64 into inference context prompt biasing.

Environment variables (100% contract-aligned with funasr_transcribe.py):
    ASR_MODE           Execution mode: 'full' (default), 'setup', 'setup_start', 'setup_status',
                       'setup_worker', 'transcribe', 'transcribe_start', 'transcribe_status',
                       or 'transcribe_worker'.
    ASR_QWEN_SIZE      Model size: '1.7B' (default -> Qwen/Qwen3-ASR-1.7B) or '0.6B' (Qwen/Qwen3-ASR-0.6B).
    ASR_QWEN_USE_ALIGNER '1' (default) enables Qwen/Qwen3-ForcedAligner-0.6B; '0' uses VAD timestamps.
    ASR_USE_SPK        '1' (default) enables zero-token sherpa-onnx speaker diarization; '0' skips it.
    ASR_SETUP_DIR      Directory for async setup status.json and setup.log (default: /content/a2t_setup_qwen3).
    ASR_SCRIPT_PATH    Remote script path used by async *_start (default: /content/a2t_bin/qwen3_asr_transcribe.py).
    ASR_JOB_CONFIG     Internal path to JSON config for async transcribe_worker.
    ASR_INPUT          Single audio/video path, HTTP(S) URL, .zip archive, directory path, or comma/newline list.
    ASR_OUT_DIR        Output directory for transcript.{txt,md,srt,json} and transcript_bundle.zip.
    ASR_WORK_DIR       Temporary work directory (default: /content/asr_work_qwen3).
    ASR_MANAGED_IN_DIR Managed upload root safe for auto-cleanup (default: /content/a2t_in).
    ASR_HOTWORDS_B64   Base64-encoded UTF-8 newline-delimited hotwords (preferred; preserves multi-word phrases).
    ASR_HOTWORDS       Space- or newline-separated hotword list (optional, legacy fallback).
    ASR_HOTWORDS_FILE  Path to a UTF-8 hotwords file (optional).
    ASR_SPK_NUM        Optional integer speaker count hint.
    ASR_NCPU           CPU thread count for VAD / speaker diarization.
    ASR_SHERPA_MODEL_DIR Cache root for Silero-VAD & zero-token speaker ONNX models (default: /content/a2t_models/sherpa).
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

QWEN_ASR_MODELS: Dict[str, str] = {
    "1.7b": "Qwen/Qwen3-ASR-1.7B",
    "0.6b": "Qwen/Qwen3-ASR-0.6B",
}
QWEN_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_TEST_URL = "https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/vad_example.wav"
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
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

SHERPA_AUX_SPECS: Dict[str, Dict[str, Any]] = {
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
    "ASR_QWEN_SIZE",
    "ASR_QWEN_USE_ALIGNER",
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


def resolve_qwen_model_id(size_raw: str = "1.7B") -> Tuple[str, str]:
    """Resolve ASR_QWEN_SIZE ('1.7B' | '0.6B') into (normalized_size, hf_repo_id)."""
    norm = (size_raw or "1.7B").strip().lower()
    if norm not in QWEN_ASR_MODELS:
        raise ValueError(f"Unsupported ASR_QWEN_SIZE: {size_raw!r}. Expected '1.7B' or '0.6B'.")
    return norm.upper(), QWEN_ASR_MODELS[norm]


def select_torch_dtype_and_attn(torch_mod: Any) -> Tuple[Any, str, Tuple[int, int]]:
    """Select safe dtype and attention backend for Colab GPUs (T4 SM75 -> float16 + native SDPA; never flash-attn)."""
    if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
        try:
            major, minor = torch_mod.cuda.get_device_capability(0)
        except Exception:
            major, minor = (7, 5)
        if int(major) < 8:
            return torch_mod.float16, "sdpa", (int(major), int(minor))
        return torch_mod.bfloat16, "sdpa", (int(major), int(minor))
    return torch_mod.float32, "sdpa", (0, 0)


def build_hotword_context(hotwords_list: Sequence[str]) -> str:
    """Format hotwords/glossary into a clean context prompt bias string for Qwen3-ASR."""
    cleaned = [str(w).strip() for w in hotwords_list if str(w).strip()]
    if not cleaned:
        return ""
    return "以下是音频中可能出现的专有名词、人名或术语，请优先准确拼写：" + "、".join(cleaned)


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


def ensure_dependencies(*, need_sherpa: bool = True) -> None:
    """Install qwen-asr / soundfile / sherpa-onnx if missing without overwriting Colab's preinstalled torch
    and strictly NEVER installing flash-attn."""
    os.environ.setdefault("TQDM_MININTERVAL", "5")
    missing_pkgs: List[str] = []
    for mod, pkg in (
        ("soundfile", "soundfile"),
        ("numpy", "numpy"),
        ("huggingface_hub", "huggingface_hub"),
        ("accelerate", "accelerate"),
    ):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing_pkgs.append(pkg)

    if need_sherpa:
        try:
            importlib.import_module("sherpa_onnx")
        except ImportError:
            missing_pkgs.append("sherpa-onnx")

    if missing_pkgs:
        print(f"[setup] Installing lightweight dependencies (preserving torch, no flash-attn): {missing_pkgs}", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", *missing_pkgs],
            timeout=300,
        )

    # Install qwen-asr with --no-deps fallback or standard pip without upgrading torch
    try:
        importlib.import_module("qwen_asr")
    except ImportError:
        print("[setup] Installing qwen-asr (preserving preinstalled torch; never installing flash-attn)", flush=True)
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", "qwen-asr"],
            capture_output=True,
            timeout=360,
        )
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to install qwen-asr:\n{err}")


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
            print(f"[qwen3-aux] Downloading {url} -> {dest}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "colab-a2t-qwen3/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_fh:
                shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
            if tmp_path.stat().st_size <= 0:
                raise RuntimeError(f"Downloaded empty file from {url}")
            os.replace(tmp_path, dest)
            return dest
        except Exception as exc:
            last_exc = exc
            print(f"[qwen3-aux] Download failed from {url}: {exc}", flush=True)
            with contextlib.suppress(OSError):
                if tmp_path.exists():
                    tmp_path.unlink()
    raise RuntimeError(f"All download URLs failed for {dest.name}: {last_exc}")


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


def ensure_sherpa_aux_models(model_dir: Path, *, use_spk: bool = True) -> Dict[str, Path]:
    """Download/cache Silero-VAD ONNX and optional zero-token speaker diarization ONNX models."""
    model_dir.mkdir(parents=True, exist_ok=True)
    resolved: Dict[str, Path] = {}

    vad_spec = SHERPA_AUX_SPECS["silero_vad"]
    vad_path = model_dir / vad_spec["filename"]
    if not vad_path.is_file() or vad_path.stat().st_size == 0:
        _download_with_fallback(vad_spec["urls"], vad_path)
    resolved["vad_model"] = vad_path

    if use_spk:
        seg_spec = SHERPA_AUX_SPECS["pyannote_seg"]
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

        emb_spec = SHERPA_AUX_SPECS["speaker_emb"]
        emb_path = model_dir / emb_spec["filename"]
        if not emb_path.is_file() or emb_path.stat().st_size == 0:
            _download_with_fallback(emb_spec["urls"], emb_path)
        resolved["spk_emb_model"] = emb_path

    return resolved


def split_audio_energy_chunks(
    samples: Any,
    sample_rate: int,
    *,
    target_chunk_sec: float = 26.0,
    max_chunk_sec: float = 30.0,
    min_chunk_sec: float = 12.0,
) -> List[Tuple[int, int, Any]]:
    """Pure-numpy fallback chunker that splits long audio near low-energy pauses in 25-30s windows."""
    import numpy as np

    total = len(samples)
    if total == 0:
        return []
    max_len = int(max_chunk_sec * sample_rate)
    if total <= max_len:
        return [(0, int(round(total * 1000.0 / sample_rate)), samples)]

    min_len = int(min_chunk_sec * sample_rate)
    target_len = int(target_chunk_sec * sample_rate)
    frame_len = max(1, int(0.05 * sample_rate))  # 50ms energy window
    chunks: List[Tuple[int, int, Any]] = []
    pos = 0

    while pos < total:
        if total - pos <= max_len:
            part = samples[pos:total]
            chunks.append(
                (int(round(pos * 1000.0 / sample_rate)), int(round(total * 1000.0 / sample_rate)), part)
            )
            break
        search_start = pos + min_len
        search_end = min(total, pos + max_len)
        best_split = min(total, pos + target_len)
        best_energy = float("inf")
        for cand in range(search_start, max(search_start + 1, search_end - frame_len), frame_len):
            seg = samples[cand : cand + frame_len]
            energy = float(np.mean(seg * seg))
            if energy < best_energy:
                best_energy = energy
                best_split = cand
        part = samples[pos:best_split]
        chunks.append(
            (int(round(pos * 1000.0 / sample_rate)), int(round(best_split * 1000.0 / sample_rate)), part)
        )
        pos = best_split
    return chunks


def segment_audio_with_vad(
    samples: Any,
    sample_rate: int,
    model_dir: Path,
    *,
    ncpu: int = 2,
    max_speech_duration: float = 28.0,
) -> List[Tuple[int, int, Any]]:
    """Split audio into 25-28s speech chunks using Silero-VAD (with energy-based fallback)."""
    try:
        import numpy as np
        import sherpa_onnx  # type: ignore[import-not-found]

        aux_paths = ensure_sherpa_aux_models(model_dir, use_spk=False)
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(aux_paths["vad_model"]),
                threshold=0.5,
                min_silence_duration=0.4,
                min_speech_duration=0.25,
                max_speech_duration=max_speech_duration,
                window_size=512,
            ),
            sample_rate=sample_rate,
            num_threads=ncpu,
            provider="cpu",
            debug=False,
        )
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=120)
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

        if raw_chunks:
            return raw_chunks
    except Exception as exc:
        print(f"[qwen3-vad] Silero-VAD unavailable ({exc}); falling back to energy chunker", flush=True)

    return split_audio_energy_chunks(samples, sample_rate)


def assign_speakers_by_overlap(
    asr_segments: Sequence[Dict[str, Any]],
    diar_segments: Sequence[Dict[str, Any]],
    *,
    nearest_fallback_ms: int = 2000,
) -> List[Dict[str, Any]]:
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
                dist = 0.0 if d_start <= mid <= d_end else min(abs(mid - d_start), abs(mid - d_end))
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
        f"# 语音转写与说话人分离结果 ({meta.get('engine', 'qwen3-asr')})",
        "",
        f"- **设备**：`{meta['gpu_name']}` (`{meta['device']}`, `{meta.get('dtype', '')}`, attn=`{meta.get('attn_implementation', 'sdpa')}`)",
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

    json_path = out_dir / "transcript.json"
    payload = {
        "engine": meta.get("engine", "qwen3-asr"),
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
    raw = explicit if explicit not in (None, "") else (os.environ.get("ASR_NCPU") or "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    return max(1, int(os.cpu_count() or 2))


def get_or_load_qwen_model(
    *,
    qwen_size: str,
    use_aligner: bool,
    torch_mod: Any,
) -> Tuple[Any, float, bool, Dict[str, Any]]:
    """Load and cache Qwen3ASRModel with T4-safe float16 + native SDPA (fallback without aligner if needed)."""
    from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

    size_norm, model_id = resolve_qwen_model_id(qwen_size)
    dtype, attn_impl, sm_cap = select_torch_dtype_and_attn(torch_mod)
    device_map = "cuda:0" if (hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available()) else "cpu"

    main_mod = sys.modules.get("__main__")
    cache = getattr(main_mod, "_COLAB_A2T_QWEN3_CACHE", None) if main_mod is not None else None
    if (
        isinstance(cache, dict)
        and cache.get("model_id") == model_id
        and cache.get("device_map") == device_map
        and cache.get("use_aligner") == use_aligner
        and cache.get("model") is not None
    ):
        print(f"[qwen3] Reusing warm cached {model_id} on {device_map}", flush=True)
        return cache["model"], 0.0, True, cache["info"]

    t0 = time.perf_counter()
    load_kwargs: Dict[str, Any] = {
        "dtype": dtype,
        "device_map": device_map,
        "attn_implementation": attn_impl,
        "max_inference_batch_size": 8,
        "max_new_tokens": 512,
    }
    aligner_active = False
    if use_aligner:
        aligner_kwargs = dict(load_kwargs)
        aligner_kwargs["forced_aligner"] = QWEN_ALIGNER_MODEL
        aligner_kwargs["forced_aligner_kwargs"] = {
            "dtype": dtype,
            "device_map": device_map,
            "attn_implementation": attn_impl,
        }
        try:
            print(
                f"[qwen3] Loading {model_id} + {QWEN_ALIGNER_MODEL} "
                f"(device={device_map}, SM={sm_cap}, dtype={dtype}, attn={attn_impl})",
                flush=True,
            )
            model = Qwen3ASRModel.from_pretrained(model_id, **aligner_kwargs)
            aligner_active = True
        except Exception as exc:
            print(
                f"[qwen3] ForcedAligner load failed ({exc}); falling back to VAD sentence timestamps",
                flush=True,
            )
            model = Qwen3ASRModel.from_pretrained(model_id, **load_kwargs)
    else:
        print(
            f"[qwen3] Loading {model_id} (no aligner, device={device_map}, SM={sm_cap}, dtype={dtype}, attn={attn_impl})",
            flush=True,
        )
        model = Qwen3ASRModel.from_pretrained(model_id, **load_kwargs)

    load_sec = time.perf_counter() - t0
    info = {
        "size": size_norm,
        "model_id": model_id,
        "dtype": str(dtype),
        "attn_implementation": attn_impl,
        "sm_capability": f"{sm_cap[0]}.{sm_cap[1]}",
        "aligner_active": aligner_active,
    }
    if main_mod is not None:
        setattr(
            main_mod,
            "_COLAB_A2T_QWEN3_CACHE",
            {
                "model_id": model_id,
                "device_map": device_map,
                "use_aligner": use_aligner,
                "model": model,
                "info": info,
            },
        )
    return model, load_sec, False, info


def _run_sherpa_diarization(
    samples: Any,
    model_dir: Path,
    *,
    ncpu: int,
    preset_spk_num: Optional[int],
    cluster_threshold: float,
) -> List[Dict[str, Any]]:
    import sherpa_onnx  # type: ignore[import-not-found]

    aux_paths = ensure_sherpa_aux_models(model_dir, use_spk=True)
    sd_config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(aux_paths["spk_seg_model"]),
            ),
            num_threads=ncpu,
            provider="cpu",
            debug=False,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(aux_paths["spk_emb_model"]),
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
        raise RuntimeError("Invalid Sherpa-ONNX speaker diarization config")
    diarizer = sherpa_onnx.OfflineSpeakerDiarization(sd_config)
    diar_raw = diarizer.process(samples).sort_by_start_time()
    return [
        {
            "start_ms": int(round(float(seg.start) * 1000.0)),
            "end_ms": int(round(float(seg.end) * 1000.0)),
            "spk": str(seg.speaker),
        }
        for seg in diar_raw
    ]


def _extract_aligned_sentences(
    result_obj: Any,
    chunk_start_ms: int,
    chunk_end_ms: int,
) -> List[Dict[str, Any]]:
    """Convert Qwen3ASRResult (with optional forced-aligner timestamps) into normalized sentences."""
    text = str(getattr(result_obj, "text", "") or "").strip()
    if not text:
        return []
    ts_list = getattr(result_obj, "time_stamps", None)
    if ts_list:
        first_s = getattr(ts_list[0], "start_time", None)
        last_e = getattr(ts_list[-1], "end_time", None)
        if first_s is not None and last_e is not None:
            s_ms = chunk_start_ms + int(round(float(first_s) * 1000.0))
            e_ms = chunk_start_ms + int(round(float(last_e) * 1000.0))
            return [
                {
                    "start_ms": max(chunk_start_ms, s_ms),
                    "end_ms": max(s_ms + 200, min(chunk_end_ms + 500, e_ms)),
                    "text": text,
                    "spk": "0",
                }
            ]
    return [
        {
            "start_ms": chunk_start_ms,
            "end_ms": max(chunk_end_ms, chunk_start_ms + 200),
            "text": text,
            "spk": "0",
        }
    ]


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
    qwen_size: str,
    use_aligner: bool,
    hotwords_list: Sequence[str],
    preset_spk_num: Optional[int],
    use_spk: bool,
    ncpu: int,
    model_dir: Path,
    cluster_threshold: float,
    cleanup_work: bool,
    cleanup_input: bool,
    managed_in_dir: Path,
) -> Dict[str, Any]:
    import numpy as np
    import soundfile as sf

    if use_cuda and hasattr(torch_mod.cuda, "reset_peak_memory_stats"):
        torch_mod.cuda.reset_peak_memory_stats()

    wav_path, audio_duration_sec = prepare_audio(input_spec, work_dir)
    size_norm, _ = resolve_qwen_model_id(qwen_size)
    engine_label = f"qwen3-asr-{size_norm.lower()}"
    print(f"[qwen3] Engine={engine_label}, Device={device} ({gpu_name}), audio={wav_path} ({audio_duration_sec:.2f}s)", flush=True)

    try:
        model, load_sec, cache_hit, model_info = get_or_load_qwen_model(
            qwen_size=qwen_size,
            use_aligner=use_aligner,
            torch_mod=torch_mod,
        )

        samples, sr = sf.read(str(wav_path), dtype="float32")
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1).astype(np.float32)
        if sr != 16000:
            raise RuntimeError(f"Expected 16kHz WAV after ffmpeg normalization, got {sr}Hz")

        infer_t0 = time.perf_counter()
        chunks = segment_audio_with_vad(samples, sr, model_dir, ncpu=ncpu, max_speech_duration=28.0)
        context_prompt = build_hotword_context(hotwords_list)
        aligner_active = bool(model_info.get("aligner_active"))

        asr_segments: List[Dict[str, Any]] = []
        for c_start_ms, c_end_ms, c_samples in chunks:
            t_kwargs: Dict[str, Any] = {
                "audio": (c_samples, sr),
                "language": None,
                "return_time_stamps": aligner_active,
            }
            if context_prompt:
                t_kwargs["context"] = context_prompt
            results = model.transcribe(**t_kwargs)
            if results:
                asr_segments.extend(_extract_aligned_sentences(results[0], c_start_ms, c_end_ms))

        diar_segments: List[Dict[str, Any]] = []
        if use_spk and len(samples) > 0:
            try:
                diar_segments = _run_sherpa_diarization(
                    samples,
                    model_dir,
                    ncpu=ncpu,
                    preset_spk_num=preset_spk_num,
                    cluster_threshold=cluster_threshold,
                )
            except Exception as spk_exc:
                print(f"[qwen3] Optional sherpa-onnx diarization failed ({spk_exc}); continuing single-speaker", flush=True)

        sentences = assign_speakers_by_overlap(asr_segments, diar_segments)
        infer_sec = time.perf_counter() - infer_t0

        peak_vram_mb = (
            torch_mod.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
        )
        full_text = " ".join(s["text"] for s in sentences).strip()
        speakers = sorted({s["spk"] for s in sentences})
        rtf = (infer_sec / audio_duration_sec) if audio_duration_sec > 0 else 0.0
        hotwords_str = "\n".join(hotwords_list) if any(" " in w for w in hotwords_list) else " ".join(hotwords_list)

        meta: Dict[str, Any] = {
            "engine": engine_label,
            "model_id": model_info.get("model_id", ""),
            "dtype": model_info.get("dtype", ""),
            "attn_implementation": model_info.get("attn_implementation", "sdpa"),
            "sm_capability": model_info.get("sm_capability", ""),
            "aligner_active": aligner_active,
            "mode": mode,
            "use_punc": True,
            "use_spk": use_spk,
            "model_cache_hit": cache_hit,
            "input": input_spec,
            "device": device,
            "gpu_name": gpu_name,
            "audio_duration_sec": round(audio_duration_sec, 3),
            "model_load_sec": round(load_sec, 3),
            "inference_sec": round(infer_sec, 3),
            "rtf": round(rtf, 4),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "speaker_count": len(speakers),
            "speakers": speakers,
            "sentence_count": len(sentences),
            "hotwords": hotwords_str,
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
        if use_cuda and hasattr(torch_mod.cuda, "empty_cache"):
            torch_mod.cuda.empty_cache()

    return {
        "meta": meta,
        "outputs": paths,
        "sentences": sentences,
    }


def _resolve_script_path(wait_sec: float = 5.0) -> Path:
    script_spec = (os.environ.get("ASR_SCRIPT_PATH") or "/content/a2t_bin/qwen3_asr_transcribe.py").strip()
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
            f"Remote script not found at {script_path}. Upload qwen3_asr_transcribe.py first."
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
    mode = str(cfg.get("mode") or "transcribe")
    input_spec = str(cfg.get("input_spec") or DEFAULT_TEST_URL).strip()
    out_dir = Path(cfg.get("out_dir") or "/content/asr_out")
    work_dir = Path(cfg.get("work_dir") or "/content/asr_work_qwen3")
    managed_in_dir = Path(cfg.get("managed_in_dir") or "/content/a2t_in")
    model_dir = Path(cfg.get("model_dir") or "/content/a2t_models/sherpa")
    qwen_size = str(cfg.get("qwen_size") or "1.7B")
    use_aligner = bool(cfg.get("use_aligner", True))
    use_spk = bool(cfg.get("use_spk", True))
    hotwords_list = list(cfg.get("hotwords_list") or [])
    if not hotwords_list and cfg.get("hotwords"):
        hotwords_list = [ln.strip() for ln in str(cfg["hotwords"]).splitlines() if ln.strip()]
    ncpu = _resolve_ncpu(cfg.get("ncpu"))
    preset_spk_num = cfg.get("preset_spk_num")
    cluster_threshold = float(cfg.get("cluster_threshold") or 0.5)
    cleanup_work = bool(cfg.get("cleanup_work", True))
    cleanup_input = bool(cfg.get("cleanup_input", True))
    bundle_zip = bool(cfg.get("bundle_zip", True))

    size_norm, _ = resolve_qwen_model_id(qwen_size)
    engine_label = f"qwen3-asr-{size_norm.lower()}"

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
    default_rtf = 0.12 if use_cuda else 1.2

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
            "engine": engine_label,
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
                qwen_size=qwen_size,
                use_aligner=use_aligner,
                hotwords_list=hotwords_list,
                preset_spk_num=preset_spk_num,
                use_spk=use_spk,
                ncpu=ncpu,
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
                device=device,
                gpu_name=gpu_name,
                use_cuda=use_cuda,
                torch_mod=torch_mod,
                qwen_size=qwen_size,
                use_aligner=use_aligner,
                hotwords_list=hotwords_list,
                preset_spk_num=preset_spk_num,
                use_spk=use_spk,
                ncpu=ncpu,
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
            "engine": engine_label,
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
        for name in ("httpx", "httpcore", "huggingface_hub", "huggingface_hub.utils._http"):
            logging.getLogger(name).setLevel(logging.WARNING)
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
            raise ValueError(f"Unsupported ASR_MODE: {mode!r}. Expected one of {sorted(valid_modes)}.")

        qwen_size, _ = resolve_qwen_model_id(os.environ.get("ASR_QWEN_SIZE") or "1.7B")
        engine_label = f"qwen3-asr-{qwen_size.lower()}"
        use_aligner = _env_flag("ASR_QWEN_USE_ALIGNER", default=True)
        use_spk = _env_flag("ASR_USE_SPK", default=True)
        setup_dir = Path(os.environ.get("ASR_SETUP_DIR") or "/content/a2t_setup_qwen3")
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
                    "engine": engine_label,
                    "qwen_size": qwen_size,
                    "use_aligner": use_aligner,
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
            child_env["ASR_QWEN_SIZE"] = qwen_size
            child_env["ASR_QWEN_USE_ALIGNER"] = "1" if use_aligner else "0"
            child_env["ASR_USE_SPK"] = "1" if use_spk else "0"
            child_env["ASR_SETUP_DIR"] = str(setup_dir)
            child_env["ASR_MANAGED_IN_DIR"] = str(managed_in_dir)
            child_env["ASR_SHERPA_MODEL_DIR"] = str(model_dir)
            child_env["PYTHONUNBUFFERED"] = "1"
            child_env["TQDM_MININTERVAL"] = "5"

            proc = _spawn_detached([sys.executable, str(script_path)], log_path, child_env)
            _atomic_write_json(
                status_path,
                {
                    "state": "starting",
                    "step": "spawned",
                    "engine": engine_label,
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
                        "engine": engine_label,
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
                    "engine": engine_label,
                    "pid": os.getpid(),
                    "progress_pct": pct,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                if extra:
                    payload.update(extra)
                _atomic_write_json(status_path, payload)

            try:
                _write_setup("installing", "pip_dependencies", 20.0)
                ensure_dependencies(need_sherpa=True)
                import torch

                use_cuda = torch.cuda.is_available()
                device = "cuda:0" if use_cuda else "cpu"
                gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
                _write_setup(
                    "downloading_models",
                    "qwen3_download",
                    50.0,
                    {"device": device, "gpu_name": gpu_name, "qwen_size": qwen_size},
                )
                ensure_sherpa_aux_models(model_dir, use_spk=use_spk)
                _, load_sec, cache_hit, model_info = get_or_load_qwen_model(
                    qwen_size=qwen_size,
                    use_aligner=use_aligner,
                    torch_mod=torch,
                )
                _write_setup(
                    "ready",
                    "completed",
                    100.0,
                    {
                        "ok": True,
                        "device": device,
                        "gpu_name": gpu_name,
                        "model_load_sec": round(load_sec, 3),
                        "cache_hit": cache_hit,
                        **model_info,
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
            hw_list = load_hotwords_list()
            job_cfg: Dict[str, Any] = {
                "mode": "transcribe_worker",
                "engine": engine_label,
                "qwen_size": qwen_size,
                "use_aligner": use_aligner,
                "use_spk": use_spk,
                "input_spec": (os.environ.get("ASR_INPUT") or DEFAULT_TEST_URL).strip(),
                "out_dir": str(out_dir),
                "work_dir": str(Path(os.environ.get("ASR_WORK_DIR") or "/content/asr_work_qwen3")),
                "managed_in_dir": str(managed_in_dir),
                "model_dir": str(model_dir),
                "cluster_threshold": cluster_threshold,
                "hotwords": load_hotwords(),
                "hotwords_list": hw_list,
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
                    "engine": engine_label,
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

            proc = _spawn_detached([sys.executable, str(script_path)], t_log_path, child_env)
            _atomic_write_json(
                t_status_path,
                {
                    "state": "starting",
                    "engine": engine_label,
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
                        "engine": engine_label,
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
            worker_engine = str(job_cfg.get("engine") or engine_label)

            def _write_t(state: str, pct: float, extra: Optional[Dict[str, Any]] = None) -> None:
                payload: Dict[str, Any] = {
                    "state": state,
                    "engine": worker_engine,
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
                    import qwen_asr  # noqa: F401
                    import soundfile  # noqa: F401
                except ImportError:
                    _write_t("running", 12.0, {"stage": "installing_deps"})
                    ensure_dependencies(need_sherpa=True)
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
                import qwen_asr  # noqa: F401
                import soundfile  # noqa: F401
            except ImportError:
                ensure_dependencies(need_sherpa=True)
        else:
            ensure_dependencies(need_sherpa=True)

        import torch

        use_cuda = torch.cuda.is_available()
        device = "cuda:0" if use_cuda else "cpu"
        gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

        if mode == "setup":
            _ensure_a2t_dirs(managed_in_dir)
            ensure_sherpa_aux_models(model_dir, use_spk=use_spk)
            _, load_sec, cache_hit, model_info = get_or_load_qwen_model(
                qwen_size=qwen_size,
                use_aligner=use_aligner,
                torch_mod=torch,
            )
            setup_summary = {
                "ok": True,
                "engine": engine_label,
                "mode": mode,
                "use_spk": use_spk,
                "device": device,
                "gpu_name": gpu_name,
                "model_load_sec": round(load_sec, 3),
                "cache_hit": cache_hit,
                **model_info,
            }
            print("=== FUNASR_SETUP_READY ===")
            print(json.dumps(setup_summary, ensure_ascii=False, indent=2))
            return

        spk_num_raw = (os.environ.get("ASR_SPK_NUM") or "").strip()
        ncpu_raw = (os.environ.get("ASR_NCPU") or "").strip()
        sync_cfg: Dict[str, Any] = {
            "mode": mode,
            "engine": engine_label,
            "qwen_size": qwen_size,
            "use_aligner": use_aligner,
            "use_spk": use_spk,
            "input_spec": (os.environ.get("ASR_INPUT") or DEFAULT_TEST_URL).strip(),
            "out_dir": str(out_dir),
            "work_dir": str(Path(os.environ.get("ASR_WORK_DIR") or "/content/asr_work_qwen3")),
            "managed_in_dir": str(managed_in_dir),
            "model_dir": str(model_dir),
            "cluster_threshold": cluster_threshold,
            "hotwords": load_hotwords(),
            "hotwords_list": load_hotwords_list(),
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
