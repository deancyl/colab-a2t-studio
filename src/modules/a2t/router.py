"""FastAPI router for Colab A2T Studio: file picking, upload, hotwords, jobs, media streaming, and exports."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response

try:
    from ...core.storage_utils import safe_decode
    from .engine_bridge import (
        A2TEngineBridge,
        SUPPORTED_ARCHIVE_EXTS,
        SUPPORTED_MEDIA_EXTS,
        plan_hardware_route,
    )
    from .job_manager import A2TJobManager, _safe_filename
except (ImportError, ValueError):
    from core.storage_utils import safe_decode  # type: ignore
    from modules.a2t.engine_bridge import (  # type: ignore
        A2TEngineBridge,
        SUPPORTED_ARCHIVE_EXTS,
        SUPPORTED_MEDIA_EXTS,
        plan_hardware_route,
    )
    from modules.a2t.job_manager import A2TJobManager, _safe_filename  # type: ignore

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
ALLOWED_UPLOAD_EXTS = SUPPORTED_MEDIA_EXTS | SUPPORTED_ARCHIVE_EXTS


MIN_COLAB_CLI_VERSION = (0, 8, 1)


def _parse_ver_tuple(ver: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(ver or ""))[:3]]
    return tuple(nums) if nums else (0, 0, 0)


def _detect_colab_cli_info(adapter: Any) -> Dict[str, Any]:
    """Read installed google-colab-cli version from local venv or sibling colab-bridge .venv without spawning."""
    ver = ""
    try:
        ver = importlib.metadata.version("google-colab-cli")
    except Exception:
        pass
    if not ver and hasattr(adapter, "resolve_bridge_dir"):
        try:
            bdir = adapter.resolve_bridge_dir()
            if bdir:
                sp = Path(bdir) / ".venv" / "Lib" / "site-packages"
                if sp.is_dir():
                    for d in sorted(sp.glob("google_colab_cli-*.dist-info"), reverse=True):
                        m = re.search(r"google_colab_cli-([0-9][0-9A-Za-z._-]*)\.dist-info$", d.name)
                        if m:
                            ver = m.group(1)
                            break
        except Exception:
            pass
    outdated = bool(ver and _parse_ver_tuple(ver) < MIN_COLAB_CLI_VERSION)
    return {
        "colab_cli_version": ver or "unknown",
        "colab_cli_min_version": "0.8.1",
        "colab_cli_outdated": outdated,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(text)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def create_a2t_router(
    *,
    adapter: Any,
    engine: A2TEngineBridge,
    job_mgr: A2TJobManager,
    data_dir: Path,
    default_hotwords_file: Path,
    cfg: Dict[str, Any],
) -> APIRouter:
    router = APIRouter(prefix="/api/a2t", tags=["a2t"])
    uploads_dir = Path(data_dir).resolve() / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    hotwords_path = job_mgr.hotwords_file
    if not hotwords_path.is_file() and default_hotwords_file.is_file():
        try:
            _atomic_write_text(hotwords_path, default_hotwords_file.read_text(encoding="utf-8-sig"))
        except OSError:
            pass

    @router.get("/engine")
    def api_engine_status():
        info = dict(engine.health_check())
        info.update(_detect_colab_cli_info(adapter))
        return {"ok": True, "engine": info}

    @router.post("/pick-files")
    def api_pick_files():
        if os.name != "nt":
            raise HTTPException(status_code=400, detail="本地系统文件框仅支持 Windows，请使用拖拽上传。")
        script = Path(__file__).resolve().parent / "pick_files.ps1"
        if not script.is_file():
            raise HTTPException(status_code=500, detail="pick_files.ps1 缺失")
        try:
            proc = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-STA",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script),
                ],
                capture_output=True,
                timeout=300,
                creationflags=CREATE_NO_WINDOW,
            )
            raw = safe_decode(proc.stdout).strip()
            parsed = json.loads(raw) if raw else {"ok": False, "cancelled": True, "paths": []}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"打开文件选择器失败: {exc}") from exc

        paths = parsed.get("paths") if isinstance(parsed.get("paths"), list) else []
        probed = [engine.probe_media_file(Path(p)) for p in paths if p and Path(p).is_file()]
        return {
            "ok": bool(parsed.get("ok")),
            "cancelled": bool(parsed.get("cancelled")),
            "files": probed,
        }

    @router.post("/upload")
    async def api_upload_files(files: List[UploadFile] = File(...)):
        max_bytes = int(float(cfg.get("max_upload_mb", 2048)) * 1024 * 1024)
        saved_items: List[Dict[str, Any]] = []
        batch_dir = uploads_dir / uuid.uuid4().hex[:10]
        batch_dir.mkdir(parents=True, exist_ok=True)
        for uf in files:
            safe_name = _safe_filename(uf.filename or "audio.wav")
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_UPLOAD_EXTS:
                raise HTTPException(status_code=400, detail=f"不支持的文件格式: {safe_name}")
            dst = batch_dir / safe_name
            written = 0
            try:
                with open(dst, "wb") as fp:
                    while True:
                        chunk = await uf.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > max_bytes:
                            raise HTTPException(status_code=413, detail=f"文件超过单文件大小上限: {safe_name}")
                        fp.write(chunk)
            except Exception:
                dst.unlink(missing_ok=True)
                raise
            finally:
                await uf.close()
            saved_items.append(engine.probe_media_file(dst))
        return {"ok": True, "files": saved_items}

    @router.post("/plan-route")
    def api_plan_route(payload: Dict[str, Any]):
        files = payload.get("files") if isinstance(payload.get("files"), list) else []
        total_dur = sum(float((f or {}).get("duration_sec") or 0.0) for f in files if isinstance(f, dict))
        accs = []
        try:
            acc_res = adapter.list_accounts(refresh_usage=False)
            accs = acc_res.get("accounts") if isinstance(acc_res, dict) else []
        except Exception:
            accs = []
        route = plan_hardware_route(
            mode=str(payload.get("mode") or "free"),
            free_strategy=str(payload.get("free_strategy") or "auto"),
            pro_gpu=str(payload.get("pro_gpu") or "T4"),
            total_duration_sec=total_dur,
            free_cpu_max_minutes=float(payload.get("free_cpu_max_minutes") or cfg.get("free_cpu_max_minutes", 15.0)),
            available_accounts=accs,
            selected_accounts=payload.get("selected_accounts") or [],
        )
        return {"ok": True, "total_duration_sec": round(total_dur, 2), "route": route}

    @router.get("/hotwords")
    def api_get_hotwords():
        raw_text = ""
        if hotwords_path.is_file():
            raw_text = hotwords_path.read_text(encoding="utf-8-sig", errors="replace")
        words = job_mgr.read_hotwords()
        return {"ok": True, "raw": raw_text, "words": words, "count": len(words)}

    @router.post("/hotwords")
    def api_save_hotwords(payload: Dict[str, Any]):
        if not isinstance(payload, dict) or "raw" not in payload:
            raise HTTPException(status_code=400, detail="请提供 raw 热词文本")
        raw_text = str(payload.get("raw") or "")
        _atomic_write_text(hotwords_path, raw_text)
        words = job_mgr.read_hotwords()
        return {"ok": True, "words": words, "count": len(words)}

    @router.get("/jobs")
    def api_list_jobs(limit: int = Query(default=50, ge=1, le=200)):
        return {
            "ok": True,
            "jobs": job_mgr.list_jobs(limit=limit),
            "active": job_mgr.get_active_jobs_summary(),
        }

    @router.get("/jobs/{job_id}")
    def api_get_job(job_id: str):
        job = job_mgr.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True, "job": job}

    @router.post("/jobs")
    def api_create_job(payload: Dict[str, Any]):
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="请求体必须为 JSON 对象")
        files = payload.get("files") if isinstance(payload.get("files"), list) else []
        mode = str(payload.get("mode") or cfg.get("preferred_mode") or "free")
        free_strategy = str(payload.get("free_strategy") or cfg.get("free_hardware_strategy") or "auto")
        pro_gpu = str(payload.get("pro_gpu") or cfg.get("pro_gpu") or "T4")
        selected_accounts = [str(a).strip() for a in (payload.get("selected_accounts") or []) if str(a).strip()]
        force_parallel = bool(payload.get("force_parallel", False))

        # Fetch fresh account list for Free/Pro hard isolation
        try:
            acc_res = adapter.list_accounts(refresh_usage=False)
            available_accounts = acc_res.get("accounts") if isinstance(acc_res, dict) else []
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"获取 Colab 账号列表失败: {exc}") from exc

        # Global conflict guard: warn/block if active jobs exist or accounts overlap
        active_info = job_mgr.get_active_jobs_summary()
        if active_info["count"] > 0:
            overlap = sorted(set(active_info["accounts"]) & set(selected_accounts)) if selected_accounts else active_info["accounts"]
            if overlap:
                raise HTTPException(
                    status_code=409,
                    detail=f"当前已有进行中的转写任务占用账号 {', '.join(overlap)}，请等待完成或改选不重叠的账号。",
                )
            if not force_parallel:
                raise HTTPException(
                    status_code=409,
                    detail="当前系统中存在进行中的转写任务，如需使用不重叠的账号并行执行，请在二次确认弹窗中确认并行。",
                )

        try:
            job = job_mgr.create_job(
                files=files,
                mode=mode,
                free_strategy=free_strategy,
                free_cpu_max_minutes=float(payload.get("free_cpu_max_minutes") or cfg.get("free_cpu_max_minutes", 15.0)),
                pro_gpu=pro_gpu,
                selected_accounts=selected_accounts,
                available_accounts=available_accounts,
                use_spk=bool(payload.get("use_spk", cfg.get("use_spk", True))),
                hotwords=payload.get("hotwords"),
                pro_auto_stop=bool(payload.get("pro_auto_stop", cfg.get("pro_auto_stop", True))),
                keep_free_warm=bool(payload.get("keep_free_warm", cfg.get("keep_free_warm", True))),
                parallel_accounts=bool(payload.get("parallel_accounts", True)),
                wait_gpu_enabled=bool(payload.get("wait_gpu_enabled", cfg.get("wait_gpu_enabled", True))),
                wait_gpu_interval_sec=float(payload.get("wait_gpu_interval_sec", cfg.get("wait_gpu_interval_sec", 60.0))),
                wait_gpu_max_minutes=float(payload.get("wait_gpu_max_minutes", cfg.get("wait_gpu_max_minutes", 30.0))),
                wait_gpu_fallback_cpu=bool(payload.get("wait_gpu_fallback_cpu", cfg.get("wait_gpu_fallback_cpu", True))),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "job": job}

    @router.post("/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str):
        ok = job_mgr.cancel_job(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail="任务不存在或已结束")
        return {"ok": True}

    @router.post("/jobs/{job_id}/fallback-cpu")
    def api_fallback_cpu(job_id: str):
        ok = job_mgr.fallback_job_to_cpu(job_id)
        if not ok:
            raise HTTPException(status_code=409, detail="仅免费模式且正在排队等 GPU 的任务可立即切换 CPU")
        return {"ok": True}

    @router.post("/jobs/{job_id}/retry-now")
    def api_retry_now(job_id: str):
        ok = job_mgr.retry_gpu_now(job_id)
        if not ok:
            raise HTTPException(status_code=409, detail="仅正在排队等 GPU 的任务支持立即重问")
        return {"ok": True}

    @router.delete("/jobs/{job_id}")
    def api_delete_job(job_id: str):
        try:
            ok = job_mgr.delete_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True}

    @router.get("/jobs/{job_id}/result")
    def api_get_result(job_id: str):
        try:
            return job_mgr.get_job_review_payload(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/jobs/{job_id}/review")
    def api_save_review(job_id: str, payload: Dict[str, Any]):
        if not isinstance(payload, dict) or not payload.get("file_key"):
            raise HTTPException(status_code=400, detail="请提供 file_key")
        try:
            return job_mgr.save_job_review(
                job_id,
                file_key=str(payload["file_key"]),
                speaker_map=payload.get("speaker_map"),
                text_overrides=payload.get("text_overrides"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/jobs/{job_id}/export")
    def api_export_transcript(
        job_id: str,
        file_key: str = Query(...),
        fmt: str = Query(default="txt", pattern="^(txt|srt|vtt|md|json)$"),
    ):
        try:
            content, media_type, filename = job_mgr.export_job_file(job_id, file_key, fmt)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        quoted = urllib.parse.quote(filename)
        headers = {"Content-Disposition": f"attachment; filename*=UTF-8''{quoted}"}
        return Response(content=content.encode("utf-8"), media_type=media_type, headers=headers)

    @router.get("/jobs/{job_id}/media/{file_key}")
    def api_stream_media(job_id: str, file_key: str):
        try:
            media_path = job_mgr.resolve_media_path(job_id, file_key)
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path=str(media_path), filename=media_path.name)

    @router.post("/jobs/{job_id}/open-output")
    def api_open_output(job_id: str):
        job = job_mgr.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        out_dir = Path(str(job.get("output_dir") or "")).resolve()
        if not out_dir.is_dir():
            raise HTTPException(status_code=404, detail="输出目录不存在")
        if os.name == "nt":
            subprocess.Popen(
                ["explorer.exe", str(out_dir)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=0x00000008,  # DETACHED_PROCESS
            )
        return {"ok": True, "path": str(out_dir)}

    return router
