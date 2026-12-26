"""Unit and API integration tests for Colab A2T Studio."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from main import create_app  # noqa: E402
from modules.a2t.engine_bridge import plan_hardware_route, render_export_content  # noqa: E402
from modules.a2t.job_manager import _balance_files_across_workers  # noqa: E402


class FakeColabAdapter:
    """Deterministic fake ColabBridgeAdapter for offline end-to-end testing."""

    def __init__(
        self,
        accounts: List[Dict[str, Any]],
        fail_t4_with_503: bool = False,
        fail_t4_times: Optional[int] = None,
    ) -> None:
        self.accounts = accounts
        self.fail_t4_with_503 = fail_t4_with_503
        self.fail_t4_times = fail_t4_times
        self.t4_attempts = 0
        self.created_runtimes: List[Dict[str, Any]] = []
        self.stopped_runtimes: List[Dict[str, Any]] = []
        self.uploaded_files: List[Dict[str, Any]] = []
        self._poll_count = 0

    def health_check(self) -> Dict[str, Any]:
        return {"ok": True, "mode": "fake"}

    def get_mcp_status_summary(self) -> Dict[str, Any]:
        return {"backend": "bridge", "official_mcp_enabled": False}

    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        return {"ok": True, "accounts": list(self.accounts)}

    def list_runtimes(self) -> Dict[str, Any]:
        return {"ok": True, "runtimes": []}

    def create_runtime(
        self,
        *,
        account: str,
        session_name: str,
        gpu: Optional[str] = None,
        high_mem: bool = False,
        fallback_gpus: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if gpu == "T4":
            self.t4_attempts += 1
            if self.fail_t4_times is not None and self.t4_attempts <= self.fail_t4_times:
                raise RuntimeError("HTTP 503 Service Unavailable: T4 capacity full")
            if self.fail_t4_times is None and self.fail_t4_with_503:
                raise RuntimeError("HTTP 503 Service Unavailable: T4 capacity full")
        rec = {"account": account, "session_name": session_name, "gpu": gpu, "high_mem": high_mem}
        self.created_runtimes.append(rec)
        return {"ok": True, "account": account, "session_name": session_name, "gpu": gpu, "reused": False}

    def stop_runtime(self, *, account: str, session_name: Optional[str] = None, stop_all_for_account: bool = False) -> Dict[str, Any]:
        self.stopped_runtimes.append({"account": account, "session_name": session_name})
        return {"ok": True}

    def upload_file(self, *, account: str, session_name: str, local_path: str, remote_path: str) -> Dict[str, Any]:
        self.uploaded_files.append({"account": account, "local_path": local_path, "remote_path": remote_path})
        return {"ok": True}

    def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 120.0, auto_create: bool = True) -> Dict[str, Any]:
        if "transcribe_start" in code:
            return {"ok": True, "stdout": json.dumps({"ok": True, "pid": 999})}
        if "transcribe_status" in code:
            self._poll_count += 1
            if self._poll_count == 1:
                return {
                    "ok": True,
                    "stdout": json.dumps({
                        "status": "running",
                        "stage": "transcribing",
                        "completed_files": 0,
                        "total_files": 1,
                        "current_file": "demo.wav",
                        "eta_sec": 12.0,
                    }),
                }
            return {
                "ok": True,
                "stdout": json.dumps({
                    "status": "done",
                    "stage": "done",
                    "completed_files": 1,
                    "total_files": 1,
                    "eta_sec": 0.0,
                }),
            }
        if "rglob('transcript.json')" in code:
            return {
                "ok": True,
                "stdout": json.dumps([
                    {"rel": "demo/transcript.json", "abs": "/content/out/demo/transcript.json", "stem": "demo"}
                ]),
            }
        return {"ok": True, "stdout": ""}

    def download_file(self, *, account: str, session_name: str, remote_path: str, local_path: str) -> Dict[str, Any]:
        sample = {
            "duration_sec": 18.5,
            "text": "大家好，欢迎参加今天的项目复盘会议。我们重点讨论下季度目标。",
            "segments": [
                {"start_ms": 0, "end_ms": 6200, "speaker": "Speaker 0", "text": "大家好，欢迎参加今天的项目复盘会议。"},
                {"start_ms": 6500, "end_ms": 14000, "speaker": "Speaker 1", "text": "我们重点讨论下季度目标。"},
            ],
        }
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        Path(local_path).write_text(json.dumps(sample, ensure_ascii=False), encoding="utf-8")
        return {"ok": True}


class TestRoutingAndExport(unittest.TestCase):
    def test_free_pro_hard_isolation_and_duration_routing(self) -> None:
        accounts = [
            {"account": "pro_acc", "tier": "pro", "ccu_balance": 100.0},
            {"account": "free_a", "tier": "free", "ccu_balance": 0.0},
            {"account": "free_b", "tier": "free", "ccu_balance": 0.0},
        ]
        # Free auto <= 15 min -> CPU first, never Pro
        r_short = plan_hardware_route(
            mode="free",
            free_strategy="auto",
            total_duration_sec=600.0,
            free_cpu_max_minutes=15.0,
            available_accounts=accounts,
        )
        self.assertIsNone(r_short["primary_gpu"])
        self.assertEqual(r_short["eligible_accounts"], ["free_a", "free_b"])
        self.assertNotIn("pro_acc", r_short["eligible_accounts"])

        # Free auto > 15 min -> T4 with CPU fallback
        r_long = plan_hardware_route(
            mode="free",
            free_strategy="auto",
            total_duration_sec=1800.0,
            free_cpu_max_minutes=15.0,
            available_accounts=accounts,
        )
        self.assertEqual(r_long["primary_gpu"], "T4")
        self.assertEqual(r_long["fallback_chain"], ["T4", None])

        # Explicit single Free account pinned to CPU
        r_pin = plan_hardware_route(
            mode="free",
            free_strategy="cpu",
            total_duration_sec=3600.0,
            available_accounts=accounts,
            selected_accounts=["free_b"],
        )
        self.assertIsNone(r_pin["primary_gpu"])
        self.assertEqual(r_pin["eligible_accounts"], ["free_b"])

        # Pro mode strictly isolates Pro accounts
        r_pro = plan_hardware_route(
            mode="pro",
            pro_gpu="L4",
            total_duration_sec=3600.0,
            available_accounts=accounts,
        )
        self.assertEqual(r_pro["primary_gpu"], "L4")
        self.assertEqual(r_pro["fallback_chain"], ["L4", "T4"])
        self.assertEqual(r_pro["eligible_accounts"], ["pro_acc"])

    def test_lpt_worker_balancing(self) -> None:
        files = [
            {"name": "a.wav", "duration_sec": 600},
            {"name": "b.wav", "duration_sec": 500},
            {"name": "c.wav", "duration_sec": 400},
            {"name": "d.wav", "duration_sec": 300},
        ]
        buckets = _balance_files_across_workers(files, 2)
        self.assertEqual(len(buckets), 2)
        sums = sorted(sum(x["duration_sec"] for x in b) for b in buckets)
        self.assertEqual(sums, [900, 900])

    def test_export_formats_with_speaker_rename_and_text_override(self) -> None:
        segs = [
            {"start_ms": 0, "end_ms": 3000, "speaker": "Speaker 0", "text": "原句一"},
            {"start_ms": 3500, "end_ms": 7200, "speaker": "Speaker 1", "text": "原句二"},
        ]
        smap = {"Speaker 0": "张三", "Speaker 1": "李四"}
        tover = {"1": "修订后的第二句"}

        txt, _, ext = render_export_content(fmt="txt", title="demo.wav", segments=segs, speaker_map=smap, text_overrides=tover)
        self.assertEqual(ext, ".txt")
        self.assertIn("[00:00] 张三: 原句一", txt)
        self.assertIn("[00:03] 李四: 修订后的第二句", txt)

        srt, _, ext = render_export_content(fmt="srt", title="demo.wav", segments=segs, speaker_map=smap, text_overrides=tover)
        self.assertEqual(ext, ".srt")
        self.assertIn("00:00:00,000 --> 00:00:03,000", srt)
        self.assertIn("李四: 修订后的第二句", srt)

        vtt, _, ext = render_export_content(fmt="vtt", title="demo.wav", segments=segs, speaker_map=smap, text_overrides=tover)
        self.assertEqual(ext, ".vtt")
        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("<v 张三>原句一", vtt)

        md, _, ext = render_export_content(fmt="md", title="demo.wav", segments=segs, speaker_map=smap, text_overrides=tover)
        self.assertEqual(ext, ".md")
        self.assertIn("**张三**", md)

        js, _, ext = render_export_content(fmt="json", title="demo.wav", segments=segs, speaker_map=smap, text_overrides=tover)
        self.assertEqual(ext, ".json")
        parsed = json.loads(js)
        self.assertEqual(parsed["segments"][1]["speaker"], "李四")
        self.assertEqual(parsed["segments"][1]["text"], "修订后的第二句")


class TestEndToEndAPI(unittest.TestCase):
    def test_full_job_lifecycle_fallback_review_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock funasr script\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            adapter = FakeColabAdapter(
                accounts=[
                    {"account": "free_1", "tier": "free", "ccu_balance": 0.0},
                    {"account": "pro_1", "tier": "pro", "ccu_balance": 50.0},
                ],
                fail_t4_with_503=True,
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)

            # 1. Health & hotwords
            h = client.get("/api/health")
            self.assertEqual(h.status_code, 200)
            self.assertTrue(h.json()["ok"])

            hw_save = client.post("/api/a2t/hotwords", json={"raw": "# comment\nFunASR\n项目复盘\n"})
            self.assertEqual(hw_save.status_code, 200)
            self.assertEqual(hw_save.json()["count"], 2)

            # 2. Submit Free T4 job (wait_gpu_enabled=False) -> 503 immediate fallback to Free CPU
            resp = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                    "use_spk": True,
                    "wait_gpu_enabled": False,
                },
            )
            self.assertEqual(resp.status_code, 200)
            job_id = resp.json()["job"]["job_id"]

            # Wait for async worker to finish
            deadline = time.time() + 10.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{job_id}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.05)

            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed")
            # Confirm T4 failed 503 and fell back to CPU on free_1
            self.assertEqual(len(adapter.created_runtimes), 1)
            self.assertIsNone(adapter.created_runtimes[0]["gpu"])

            # 3. Review & speaker rename + export
            res_data = client.get(f"/api/a2t/jobs/{job_id}/result").json()
            self.assertEqual(len(res_data["items"]), 1)
            fkey = res_data["items"][0]["file_key"]

            rev = client.post(
                f"/api/a2t/jobs/{job_id}/review",
                json={"file_key": fkey, "speaker_map": {"Speaker 0": "主持人"}, "text_overrides": {"0": "大家好！"}},
            )
            self.assertEqual(rev.status_code, 200)

            exp = client.get(f"/api/a2t/jobs/{job_id}/export", params={"file_key": fkey, "fmt": "srt"})
            self.assertEqual(exp.status_code, 200)
            self.assertIn("主持人: 大家好！", exp.text)

            # 4. Media endpoint streams original audio file
            media = client.get(f"/api/a2t/jobs/{job_id}/media/{fkey}")
            self.assertEqual(media.status_code, 200)
            self.assertTrue(media.content.startswith(b"RIFF"))

            # 5. Pro mode job auto-stops runtime on completion
            pro_resp = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 30.0, "size_mb": 0.01}],
                    "mode": "pro",
                    "pro_gpu": "L4",
                    "selected_accounts": ["pro_1"],
                    "pro_auto_stop": True,
                },
            )
            self.assertEqual(pro_resp.status_code, 200)
            pro_jid = pro_resp.json()["job"]["job_id"]
            deadline = time.time() + 10.0
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{pro_jid}").json()["job"]
                if jr["status"] in {"completed", "failed"}:
                    self.assertEqual(jr["status"], "completed")
                    break
                time.sleep(0.05)
            self.assertTrue(any(s["account"] == "pro_1" for s in adapter.stopped_runtimes))

    def test_waiting_gpu_sniping_succeeds_on_later_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            adapter = FakeColabAdapter(
                accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}],
                fail_t4_times=2,
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)
            resp = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                    "wait_gpu_enabled": True,
                    "wait_gpu_interval_sec": 0.08,
                    "wait_gpu_max_minutes": 1.0,
                },
            )
            self.assertEqual(resp.status_code, 200)
            jid = resp.json()["job"]["job_id"]
            deadline = time.time() + 10.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed")
            self.assertEqual(adapter.t4_attempts, 3)
            self.assertEqual(adapter.created_runtimes[0]["gpu"], "T4")

    def test_waiting_gpu_instant_fallback_to_cpu_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            adapter = FakeColabAdapter(
                accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}],
                fail_t4_with_503=True,
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)
            resp = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                    "wait_gpu_enabled": True,
                    "wait_gpu_interval_sec": 30.0,
                    "wait_gpu_max_minutes": 10.0,
                },
            )
            self.assertEqual(resp.status_code, 200)
            jid = resp.json()["job"]["job_id"]

            # Wait until job enters waiting_gpu
            deadline = time.time() + 5.0
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] == "waiting_gpu":
                    break
                time.sleep(0.05)
            self.assertEqual(client.get(f"/api/a2t/jobs/{jid}").json()["job"]["status"], "waiting_gpu")

            # Click instant fallback to Free CPU
            fb = client.post(f"/api/a2t/jobs/{jid}/fallback-cpu")
            self.assertEqual(fb.status_code, 200)

            deadline = time.time() + 10.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed")
            self.assertIsNone(adapter.created_runtimes[0]["gpu"])
            self.assertEqual(adapter.created_runtimes[0]["session_name"], "asr-cpu-task")

    def test_waiting_gpu_cancel_does_not_affect_parallel_cpu_job(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            adapter = FakeColabAdapter(
                accounts=[
                    {"account": "free_1", "tier": "free", "ccu_balance": 0.0},
                    {"account": "free_2", "tier": "free", "ccu_balance": 0.0},
                ],
                fail_t4_with_503=True,
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)

            # Job A waits for T4 on free_1
            r_a = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                    "wait_gpu_enabled": True,
                    "wait_gpu_interval_sec": 30.0,
                    "wait_gpu_max_minutes": 10.0,
                },
            )
            self.assertEqual(r_a.status_code, 200)
            jid_a = r_a.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if client.get(f"/api/a2t/jobs/{jid_a}").json()["job"]["status"] == "waiting_gpu":
                    break
                time.sleep(0.05)

            # Job B runs CPU in parallel on free_2 (non-overlapping account)
            r_b = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 120.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "cpu",
                    "selected_accounts": ["free_2"],
                    "force_parallel": True,
                },
            )
            self.assertEqual(r_b.status_code, 200)
            jid_b = r_b.json()["job"]["job_id"]

            # Cancel A while B runs
            self.assertEqual(client.post(f"/api/a2t/jobs/{jid_a}/cancel").status_code, 200)

            deadline = time.time() + 10.0
            while time.time() < deadline:
                jb = client.get(f"/api/a2t/jobs/{jid_b}").json()["job"]
                if jb["status"] in {"completed", "failed", "cancelled"}:
                    self.assertEqual(jb["status"], "completed")
                    break
                time.sleep(0.05)
            self.assertEqual(client.get(f"/api/a2t/jobs/{jid_a}").json()["job"]["status"], "cancelled")

    def test_fail_fast_on_412_and_quota_without_entering_waiting_gpu(self) -> None:
        from src.modules.a2t.job_manager import _is_retryable_gpu_error

        self.assertTrue(_is_retryable_gpu_error("HTTP 503 Service Unavailable"))
        self.assertTrue(_is_retryable_gpu_error("NO_RUNTIMES capacity temporarily unavailable"))
        self.assertFalse(_is_retryable_gpu_error("HTTP 412 Too many assignments"))
        self.assertFalse(_is_retryable_gpu_error("Quota exceeded: usage limit reached"))
        self.assertFalse(_is_retryable_gpu_error("GPU_INELIGIBLE: cannot assign T4"))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            class Fail412Adapter(FakeColabAdapter):
                def __init__(self, accounts):
                    super().__init__(accounts=accounts)
                    self.attempts = 0

                def create_runtime(self, *, account=None, session_name=None, gpu=None, high_mem=False):
                    if gpu is not None:
                        self.attempts += 1
                        raise RuntimeError("HTTP 412 Too many assignments")
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem)

            adapter = Fail412Adapter(accounts=[{"account": "pro_1", "tier": "pro", "ccu_balance": 50.0}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 30.0, "size_mb": 0.01}],
                    "mode": "pro",
                    "pro_gpu": "L4",
                    "selected_accounts": ["pro_1"],
                    "wait_gpu_enabled": True,
                    "wait_gpu_interval_sec": 30.0,
                    "wait_gpu_max_minutes": 10.0,
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "failed")
            self.assertEqual(adapter.attempts, 1)
            self.assertIn("412", str(final_job.get("error") or ""))
            self.assertIsInstance(final_job.get("conflict_412"), dict)
            self.assertEqual(final_job["conflict_412"].get("account"), "pro_1")
            self.assertIn("colab.research.google.com", str(final_job["conflict_412"].get("colab_url") or ""))

    def test_health_multikey_remove_account_and_bounded_log(self) -> None:
        from src.core.desktop_shell import append_bounded_log, compute_disk_build_id

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")

            # compute_disk_build_id tracks .js/.css/.html changes
            watch_dir = tdir / "src_watch"
            (watch_dir / "static").mkdir(parents=True)
            js_file = watch_dir / "static" / "app.js"
            js_file.write_text("console.log(1);\n", encoding="utf-8")
            bid1 = compute_disk_build_id(watch_dir)
            time.sleep(0.02)
            js_file.write_text("console.log(2222);\n", encoding="utf-8")
            bid2 = compute_disk_build_id(watch_dir)
            self.assertNotEqual(bid1, bid2)

            # append_bounded_log keeps log file bounded
            log_file = tdir / "app.log"
            for i in range(60):
                append_bounded_log(log_file, f"line-{i}-" + ("x" * 100), max_bytes=2048)
            self.assertLessEqual(log_file.stat().st_size, 2200)
            self.assertIn("line-59-", log_file.read_text(encoding="utf-8"))

            removed_accounts: list[str] = []

            class RemovableAdapter(FakeColabAdapter):
                def remove_account(self, account: str):
                    removed_accounts.append(account)
                    return {"ok": True, "account": account, "removed": True}

            adapter = RemovableAdapter(accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)

            h = client.get("/api/health").json()
            self.assertIn("buildStale", h)
            self.assertIn("build_stale", h)
            self.assertIn("needs_restart", h)
            self.assertEqual(h["buildStale"], h["needs_restart"])

            rm = client.post("/api/accounts/remove", json={"account": "free_1"})
            self.assertEqual(rm.status_code, 200)
            self.assertEqual(removed_accounts, ["free_1"])

    def test_waiting_gpu_retry_now_and_probe_adopt_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            # Part 1: retry-now wakes waiting_gpu immediately without waiting 30s
            adapter = FakeColabAdapter(
                accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}],
                fail_t4_times=1,
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                    "wait_gpu_enabled": True,
                    "wait_gpu_interval_sec": 30.0,
                    "wait_gpu_max_minutes": 10.0,
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if client.get(f"/api/a2t/jobs/{jid}").json()["job"]["status"] == "waiting_gpu":
                    break
                time.sleep(0.05)

            t0 = time.monotonic()
            rn = client.post(f"/api/a2t/jobs/{jid}/retry-now")
            self.assertEqual(rn.status_code, 200)
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed")
            self.assertLess(time.monotonic() - t0, 5.0)

            # Part 2: probe_account_eligibility -> adopt_runtime avoids create_runtime
            adopted_calls: list[str] = []

            class AdoptableAdapter(FakeColabAdapter):
                def probe_account_eligibility(self, account: str, gpu: str = "T4"):
                    return {"ok": True, "gpu_eligible": True, "assignments_count": 1}

                def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4"):
                    adopted_calls.append(f"{account}:{gpu}")
                    return {"ok": True, "adopted": True, "account": account, "session_name": session_name, "gpu": gpu}

            adapter2 = AdoptableAdapter(accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}])
            app2 = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs2"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter2,
            )
            client2 = TestClient(app2)
            r2 = client2.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                },
            )
            self.assertEqual(r2.status_code, 200)
            jid2 = r2.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                jr2 = client2.get(f"/api/a2t/jobs/{jid2}").json()["job"]
                if jr2["status"] in {"completed", "failed", "cancelled"}:
                    self.assertEqual(jr2["status"], "completed")
                    break
                time.sleep(0.05)
            self.assertEqual(adopted_calls, ["free_1:T4"])
            self.assertEqual(adapter2.created_runtimes, [])

    def test_tray_on_release_gpu_callback_and_frontend_form_dirty_guard(self) -> None:
        import inspect
        import main as main_mod
        from src.core.desktop_shell import run_desktop_main, run_tray_main_loop

        # 1. Verify on_release_gpu signature and tray menu label alignment with colab-studio-core
        self.assertIn("on_release_gpu", inspect.signature(run_tray_main_loop).parameters)
        self.assertIn("on_release_gpu", inspect.signature(run_desktop_main).parameters)
        shell_src = (SRC_DIR / "core" / "desktop_shell.py").read_text(encoding="utf-8")
        self.assertIn("释放云端 GPU（停止全部算力）", shell_src)
        main_src = (SRC_DIR / "main.py").read_text(encoding="utf-8")
        self.assertIn("on_release_gpu=_release_all_gpu", main_src)

        # Verify _release_all_gpu stops runtimes across all bound accounts
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            adapter = FakeColabAdapter(
                accounts=[
                    {"account": "free_1", "tier": "free", "ccu_balance": 0.0},
                    {"account": "pro_1", "tier": "pro", "ccu_balance": 20.0},
                ]
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            main_mod._release_all_gpu(app)
            stopped_accs = sorted(x["account"] for x in adapter.stopped_runtimes)
            self.assertEqual(stopped_accs, ["free_1", "pro_1"])

        # 2. Verify frontend formDirty guard in src/static/app.js
        app_js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn("formDirty: false", app_js)
        self.assertIn('document.querySelector(".sidebar")', app_js)
        self.assertIn("if (!force && state.formDirty) return;", app_js)
        self.assertNotIn("savePreferences(", app_js)

    def test_v112_stop_all_runtimes_and_oauth_login_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")

            class OAuthAdapter(FakeColabAdapter):
                def login_start(self, account_hint=None, label=None):
                    return {"flow_id": "flow_abc123", "auth_url": "https://accounts.google.com/o/oauth2/v2/auth?mock=1"}

            adapter = OAuthAdapter(
                accounts=[
                    {"account": "free_1", "tier": "free", "ccu_balance": 0.0},
                    {"account": "pro_1", "tier": "pro", "ccu_balance": 30.0},
                ]
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            client = TestClient(app)

            # 1. /api/runtimes/stop-all must exist (no 404) and stop all accounts
            r_stop = client.post("/api/runtimes/stop-all")
            self.assertEqual(r_stop.status_code, 200)
            body = r_stop.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["stopped_accounts"], ["free_1", "pro_1"])

            # 2. /api/accounts/login/start returns wrapped data and app.js unwraps res.data
            r_login = client.post("/api/accounts/login/start", json={"account_hint": "free_2"})
            self.assertEqual(r_login.status_code, 200)
            self.assertEqual(r_login.json()["data"]["flow_id"], "flow_abc123")
            app_js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
            self.assertIn("const data = (res && res.data) || res || {};", app_js)
            self.assertIn("state.loginFlowId = data.flow_id", app_js)

    def test_v112_adopt_runtime_preserves_adopted_session_name_and_hardware(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            demo_audio = tdir / "demo.wav"
            demo_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            used_sessions: list[str] = []

            class RealSchemaAdoptAdapter(FakeColabAdapter):
                def probe_account_eligibility(self, account: str, gpu: str = "T4"):
                    return {"ok": True, "gpu_eligible": True, "assignments_count": 1}

                def adopt_runtime(self, *, account: str, session_name: str, gpu: str = "T4"):
                    # Match real bridge_worker_cli.py schema: returns existing session_name + "hardware" key
                    return {
                        "ok": True,
                        "adopted": True,
                        "account": account,
                        "session_name": "asr-existing-99",
                        "hardware": "T4",
                    }

                def upload_file(self, *, account: str, session_name: str, local_path: str, remote_path: str):
                    used_sessions.append(session_name)
                    return super().upload_file(account=account, session_name=session_name, local_path=local_path, remote_path=remote_path)

                def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 120.0, auto_create: bool = True):
                    used_sessions.append(session_name)
                    return super().exec_code(account=account, session_name=session_name, code=code, timeout_sec=timeout_sec, auto_create=auto_create)

            adapter = RealSchemaAdoptAdapter(accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(demo_audio), "name": "demo.wav", "duration_sec": 1200.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 6.0
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    self.assertEqual(jr["status"], "completed")
                    break
                time.sleep(0.05)
            self.assertTrue(used_sessions)
            self.assertTrue(all(s == "asr-existing-99" for s in used_sessions))

    def test_v112_mcp_download_error_raises_mcp_error_not_name_error(self) -> None:
        from unittest.mock import patch
        import urllib.error
        from src.core.colab_mcp_client import ColabMCPError, OfficialColabMCPClient

        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "out.bin"
            client = OfficialColabMCPClient(token_provider=lambda: "tok")

            class _FailOpener:
                def open(self, req, timeout=None):
                    raise urllib.error.URLError("simulated network failure")

            with patch.object(client, "_build_opener", return_value=_FailOpener()):
                with self.assertRaises(ColabMCPError):
                    client.download_file({"url": "https://example.invalid", "token": "t"}, "remote.bin", dst)
            self.assertFalse(dst.exists())
            self.assertEqual(list(Path(tmp).glob("*.part")), [])

    def test_v112_detect_colab_cli_info_via_resolve_runtime_paths(self) -> None:
        from unittest.mock import patch
        from src.modules.a2t.router import _detect_colab_cli_info

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "colab-bridge"
            dist = bdir / ".venv" / "Lib" / "site-packages" / "google_colab_cli-0.7.9.dist-info"
            dist.mkdir(parents=True)

            class _PathAdapter:
                def resolve_runtime_paths(self):
                    return {"ok": True, "home_dir": bdir}

            with patch("importlib.metadata.version", side_effect=Exception("not in local venv")):
                info = _detect_colab_cli_info(_PathAdapter())
            self.assertEqual(info["colab_cli_version"], "0.7.9")
            self.assertTrue(info["colab_cli_outdated"])

    def test_v112_atomic_conflict_guard_and_delete_job_cleans_uploads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            uploads_dir = tdir / "uploads"
            batch_dir = uploads_dir / "batch01"
            batch_dir.mkdir(parents=True)
            uploaded_audio = batch_dir / "up.wav"
            uploaded_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            external_audio = tdir / "orig.wav"
            external_audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            adapter = FakeColabAdapter(
                accounts=[{"account": "free_1", "tier": "free", "ccu_balance": 0.0}],
                fail_t4_with_503=True,
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "uploads_dir": str(uploads_dir),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)

            # Job 1 enters waiting_gpu on free_1
            r1 = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [
                        {"path": str(uploaded_audio), "name": "up.wav", "duration_sec": 1200.0, "size_mb": 0.01},
                        {"path": str(external_audio), "name": "orig.wav", "duration_sec": 10.0, "size_mb": 0.01},
                    ],
                    "mode": "free",
                    "free_strategy": "t4",
                    "selected_accounts": ["free_1"],
                    "wait_gpu_enabled": True,
                    "wait_gpu_interval_sec": 30.0,
                    "wait_gpu_max_minutes": 10.0,
                },
            )
            self.assertEqual(r1.status_code, 200)
            jid1 = r1.json()["job"]["job_id"]

            # Atomic conflict guard rejects overlapping account with HTTP 409
            r2 = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(external_audio), "name": "orig.wav", "duration_sec": 10.0, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "cpu",
                    "selected_accounts": ["free_1"],
                },
            )
            self.assertEqual(r2.status_code, 409)

            # Cancel & delete job 1 -> cleans uploads copy and event dicts, preserves external_audio
            self.assertEqual(client.post(f"/api/a2t/jobs/{jid1}/cancel").status_code, 200)
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if client.get(f"/api/a2t/jobs/{jid1}").json()["job"]["status"] == "cancelled":
                    break
                time.sleep(0.05)

            self.assertEqual(client.delete(f"/api/a2t/jobs/{jid1}").status_code, 200)
            self.assertFalse(uploaded_audio.exists())
            self.assertTrue(external_audio.exists())
            jm = app.state.job_mgr
            self.assertNotIn(jid1, jm._fallback_cpu_events)
            self.assertNotIn(jid1, jm._retry_now_events)
            self.assertNotIn(jid1, jm._threads)

    def test_v112_parallel_shards_partial_success_preserves_completed_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            a1 = tdir / "a1.wav"
            a2 = tdir / "a2.wav"
            a1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            a2.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            class PartialFailAdapter(FakeColabAdapter):
                def create_runtime(self, *, account: str, session_name: str, gpu: Optional[str] = None, high_mem: bool = False, fallback_gpus=None):
                    if session_name.endswith("-2"):
                        raise RuntimeError("HTTP 401 unauthorized simulated shard 2 failure")
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem, fallback_gpus=fallback_gpus)

            adapter = PartialFailAdapter(
                accounts=[
                    {"account": "free_1", "tier": "free", "ccu_balance": 0.0},
                    {"account": "free_2", "tier": "free", "ccu_balance": 0.0},
                ]
            )
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "poll_interval_sec": 0.05,
                },
                adapter_override=adapter,
            )
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [
                        {"path": str(a1), "name": "a1.wav", "duration_sec": 60.0, "size_mb": 0.01},
                        {"path": str(a2), "name": "a2.wav", "duration_sec": 60.0, "size_mb": 0.01},
                    ],
                    "mode": "free",
                    "free_strategy": "cpu",
                    "selected_accounts": ["free_1", "free_2"],
                    "parallel_accounts": True,
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 10.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.05)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed")
            self.assertGreaterEqual(len(final_job.get("results") or []), 1)
            self.assertIn("分片", str(final_job.get("error") or ""))
            res_payload = client.get(f"/api/a2t/jobs/{jid}/result").json()
            self.assertGreaterEqual(len(res_payload.get("items") or []), 1)

    def test_v112_frontend_review_save_button_and_hygiene(self) -> None:
        html = (SRC_DIR / "static" / "index.html").read_text(encoding="utf-8")
        app_js = (SRC_DIR / "static" / "app.js").read_text(encoding="utf-8")
        # #btnSaveReview must be outside #speakerRenameBar so solo/no-speaker mode can still save
        spk_bar_idx = html.index('id="speakerRenameBar"')
        save_btn_idx = html.index('id="btnSaveReview"')
        self.assertLess(save_btn_idx, spk_bar_idx)
        self.assertIn("reviewDirty: false", app_js)
        self.assertIn("submittingJob: false", app_js)
        self.assertIn("syncPresetHighlight", app_js)
        self.assertNotIn("pendingJobPayload", app_js)

    def test_v113_poll_timeout_triggers_pro_stop_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            a1 = tdir / "hang.wav"
            a1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            class HangingStatusAdapter(FakeColabAdapter):
                def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 300.0, auto_create: bool = False):
                    if "transcribe_status" in code:
                        return {
                            "ok": True,
                            "stdout": json.dumps({"status": "running", "stage": "transcribing", "completed_files": 0, "total_files": 1}),
                        }
                    return super().exec_code(account=account, session_name=session_name, code=code, timeout_sec=timeout_sec, auto_create=auto_create)

            adapter = HangingStatusAdapter(accounts=[{"account": "pro_1", "tier": "pro", "ccu_balance": 50.0}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            app.state.job_mgr.poll_interval_sec = 0.02
            app.state.job_mgr.max_poll_sec_override = 0.12
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(a1), "name": "hang.wav", "duration_sec": 30.0, "size_mb": 0.01}],
                    "mode": "pro",
                    "pro_gpu": "T4",
                    "pro_auto_stop": False,
                    "selected_accounts": ["pro_1"],
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.03)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "failed")
            self.assertIn("最大允许时长", str(final_job.get("error") or ""))
            # Even with pro_auto_stop=False, failed job must immediately stop Pro runtime
            self.assertTrue(any(r.get("account") == "pro_1" for r in adapter.stopped_runtimes))

    def test_v113_poll_consecutive_errors_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            a1 = tdir / "err.wav"
            a1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            class BrokenPollAdapter(FakeColabAdapter):
                def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 300.0, auto_create: bool = False):
                    if "transcribe_status" in code:
                        raise RuntimeError("transient connection reset")
                    return super().exec_code(account=account, session_name=session_name, code=code, timeout_sec=timeout_sec, auto_create=auto_create)

            adapter = BrokenPollAdapter(accounts=[{"account": "pro_1", "tier": "pro", "ccu_balance": 50.0}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            app.state.job_mgr.poll_interval_sec = 0.01
            app.state.job_mgr.poll_max_consecutive_errors = 3
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(a1), "name": "err.wav", "duration_sec": 30.0, "size_mb": 0.01}],
                    "mode": "pro",
                    "pro_gpu": "T4",
                    "selected_accounts": ["pro_1"],
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.03)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "failed")
            self.assertIn("熔断止损", str(final_job.get("error") or ""))
            self.assertTrue(any(r.get("account") == "pro_1" for r in adapter.stopped_runtimes))

    def test_v120_real_funasr_multiline_status_and_sentences_schema(self) -> None:
        """P0 regression: real funasr_transcribe.py multi-line indent=2 status + sentences/spk transcript.json."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            a1 = tdir / "meeting.wav"
            a1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            class RealSchemaAdapter(FakeColabAdapter):
                def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 300.0, auto_create: bool = False):
                    if "transcribe_status" in code:
                        payload = {
                            "state": "completed",
                            "stage": "done",
                            "completed_files": 1,
                            "total_files": 1,
                            "current_file": "meeting.wav",
                            "eta_sec": 0.0,
                            "pid_alive": False,
                            "log_tail": ["all done"],
                        }
                        return {
                            "ok": True,
                            "stdout": "=== FUNASR_TRANSCRIBE_STATUS ===\n" + json.dumps(payload, ensure_ascii=False, indent=2),
                        }
                    return super().exec_code(account=account, session_name=session_name, code=code, timeout_sec=timeout_sec, auto_create=auto_create)

                def download_file(self, *, account: str, session_name: str, remote_path: str, local_path: str) -> Dict[str, Any]:
                    real_transcript = {
                        "meta": {"engine": "seaco-paraformer", "device": "cuda:0"},
                        "engine": "seaco-paraformer",
                        "device": "cuda:0",
                        "duration_sec": 12.5,
                        "full_text": "你好，欢迎使用 Google Colab。今天测试多说话人。",
                        "sentences": [
                            {"index": 1, "spk": "0", "start_ms": 0, "end_ms": 5000, "text": "你好，欢迎使用 Google Colab。"},
                            {"index": 2, "spk": "1", "start_ms": 5200, "end_ms": 12500, "text": "今天测试多说话人。"},
                        ],
                    }
                    Path(local_path).write_text(json.dumps(real_transcript, ensure_ascii=False, indent=2), encoding="utf-8")
                    return {"ok": True}

            adapter = RealSchemaAdapter(accounts=[{"account": "free_1", "tier": "free"}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            app.state.job_mgr.poll_interval_sec = 0.01
            client = TestClient(app)

            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(a1), "name": "meeting.wav", "duration_sec": 12.5, "size_mb": 0.01}],
                    "mode": "free",
                    "free_strategy": "cpu",
                    "asr_engine": "funasr",
                    "selected_accounts": ["free_1"],
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.02)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "completed", msg=str(final_job.get("error")))
            res_item = final_job["results"][0]
            self.assertEqual(res_item["segment_count"], 2)
            self.assertEqual(res_item["speakers"], ["0", "1"])

            rev = client.get(f"/api/a2t/jobs/{jid}/result").json()
            self.assertTrue(rev["ok"])
            self.assertEqual(len(rev["items"][0]["segments"]), 2)
            self.assertEqual(rev["items"][0]["speakers"], ["0", "1"])

            fk = res_item["file_key"]
            sv = client.post(
                f"/api/a2t/jobs/{jid}/review",
                json={"file_key": fk, "speaker_map": {"0": "主持人", "1": "嘉宾"}, "text_overrides": {"0": "你好，欢迎使用 Colab A2T。"}},
            )
            self.assertEqual(sv.status_code, 200)
            # Atomic write leaves no stray .tmp files in output dir
            out_dir = Path(res_item["transcript_json"]).parent
            self.assertEqual(list(out_dir.glob("*.tmp")), [])

            for fmt in ("txt", "srt", "vtt", "md", "json"):
                er = client.get(f"/api/a2t/jobs/{jid}/export?fmt={fmt}&file_key={fk}")
                self.assertEqual(er.status_code, 200)
                self.assertIn("主持人", er.text)
                self.assertIn("Colab A2T", er.text)

    def test_v120_remote_crashed_or_exited_state_fails_fast(self) -> None:
        """P0 regression: remote state='crashed_or_exited' with log_tail fails fast and stops Pro runtime."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            a1 = tdir / "crash.wav"
            a1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            class CrashedStatusAdapter(FakeColabAdapter):
                def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 300.0, auto_create: bool = False):
                    if "transcribe_status" in code:
                        payload = {
                            "state": "crashed_or_exited",
                            "pid_alive": False,
                            "log_tail": ["line 1", "RuntimeError: CUDA OOM killed"],
                        }
                        return {
                            "ok": True,
                            "stdout": "=== FUNASR_TRANSCRIBE_STATUS ===\n" + json.dumps(payload, indent=2),
                        }
                    return super().exec_code(account=account, session_name=session_name, code=code, timeout_sec=timeout_sec, auto_create=auto_create)

            adapter = CrashedStatusAdapter(accounts=[{"account": "pro_1", "tier": "pro", "ccu_balance": 50.0}])
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            app.state.job_mgr.poll_interval_sec = 0.01
            client = TestClient(app)
            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(a1), "name": "crash.wav", "duration_sec": 20.0, "size_mb": 0.01}],
                    "mode": "pro",
                    "pro_gpu": "T4",
                    "asr_engine": "funasr",
                    "selected_accounts": ["pro_1"],
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            final_job = None
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    final_job = jr
                    break
                time.sleep(0.02)
            self.assertIsNotNone(final_job)
            self.assertEqual(final_job["status"], "failed")
            self.assertIn("CUDA OOM killed", str(final_job.get("error") or ""))
            self.assertTrue(any(s.get("account") == "pro_1" for s in adapter.stopped_runtimes))

    def test_v120_config_validation_ignored_keys_and_zero_values(self) -> None:
        """P1 regression: POST /api/config strict validation, ignored_keys reporting, and zero-value preservation."""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_file = tdir / "config.json"
            cfg_file.write_text(json.dumps({"port": 18805, "pro_post_idle_stop_sec": 0}), encoding="utf-8")
            adapter = FakeColabAdapter(accounts=[{"account": "free_1", "tier": "free"}])
            app = create_app(
                config_file=cfg_file,
                config_override={
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                    "pro_post_idle_stop_sec": 0,
                },
                adapter_override=adapter,
            )
            self.assertEqual(app.state.job_mgr.pro_post_idle_stop_sec, 0.0)
            client = TestClient(app)

            for bad_payload in (
                {"preferred_mode": "nuclear"},
                {"free_hardware_strategy": "gpu"},
                {"pro_gpu": "V100"},
                {"asr_engine": "unknown_model"},
                {"free_cpu_max_minutes": -5},
                {"wait_gpu_max_minutes": "not_a_number"},
                {"parallel_accounts": "yes"},
            ):
                br = client.post("/api/config", json=bad_payload)
                self.assertEqual(br.status_code, 400, msg=f"Expected 400 for {bad_payload}")
                self.assertTrue(bool(br.json().get("detail")))

            ok_r = client.post(
                "/api/config",
                json={
                    "parallel_accounts": False,
                    "asr_engine": "seaco",
                    "free_cpu_max_minutes": 0,
                    "max_upload_mb": 9999,
                },
            )
            self.assertEqual(ok_r.status_code, 200)
            body = ok_r.json()
            self.assertIn("max_upload_mb", body.get("ignored_keys", []))

            cfg_view = client.get("/api/config").json()["config"]
            self.assertIs(cfg_view["parallel_accounts"], False)
            self.assertEqual(cfg_view["asr_engine"], "seaco")
            self.assertEqual(cfg_view["free_cpu_max_minutes"], 0.0)

            # free_cpu_max_minutes=0 must route 2-min audio to T4 rather than falling back to 15.0 CPU
            pr = client.post(
                "/api/a2t/plan-route",
                json={
                    "files": [{"name": "short.wav", "duration_sec": 120.0}],
                    "mode": "free",
                    "free_strategy": "auto",
                    "free_cpu_max_minutes": 0,
                    "selected_accounts": ["free_1"],
                },
            )
            self.assertEqual(pr.status_code, 200)
            self.assertEqual(pr.json()["route"]["primary_gpu"], "T4")

            # Smoke test static frontend assets & health endpoint
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/static/app.js").status_code, 200)
            self.assertEqual(client.get("/static/styles.css").status_code, 200)
            hr = client.get("/api/health")
            self.assertEqual(hr.status_code, 200)
            self.assertIn("buildStale", hr.json())

    def test_v120_hotwords_b64_and_asr_engine_routing(self) -> None:
        """P1/P2 regression: ASR_HOTWORDS_B64 preserves multi-word phrases & asr_engine routing contract."""
        import base64

        accs_free = [{"account": "free_1", "tier": "free"}]
        accs_pro = [{"account": "pro_1", "tier": "pro", "ccu_balance": 50.0}]

        r_cpu = plan_hardware_route(
            mode="free", free_strategy="cpu", total_duration_sec=60.0, available_accounts=accs_free, asr_engine="auto"
        )
        self.assertEqual(r_cpu["asr_engine"], "sherpa")

        r_gpu_hw = plan_hardware_route(
            mode="pro", pro_gpu="T4", total_duration_sec=60.0, available_accounts=accs_pro, asr_engine="auto", has_hotwords=True
        )
        self.assertEqual(r_gpu_hw["asr_engine"], "seaco")

        r_gpu_no_hw = plan_hardware_route(
            mode="pro", pro_gpu="T4", total_duration_sec=60.0, available_accounts=accs_pro, asr_engine="auto", has_hotwords=False
        )
        self.assertEqual(r_gpu_no_hw["asr_engine"], "funasr")

        with self.assertRaises(ValueError):
            plan_hardware_route(
                mode="free", free_strategy="cpu", total_duration_sec=60.0, available_accounts=accs_free, asr_engine="qwen3"
            )

        r_qwen = plan_hardware_route(
            mode="pro", pro_gpu="T4", total_duration_sec=60.0, available_accounts=accs_pro, asr_engine="qwen3"
        )
        self.assertEqual(r_qwen["asr_engine"], "qwen3")

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_engine = tdir / "funasr_transcribe.py"
            fake_engine.write_text("# mock\n", encoding="utf-8")
            a1 = tdir / "hw.wav"
            a1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            captured_start_codes: List[str] = []

            class CaptureStartAdapter(FakeColabAdapter):
                def exec_code(self, *, account: str, session_name: str, code: str, timeout_sec: float = 300.0, auto_create: bool = False):
                    if "transcribe_start" in code:
                        captured_start_codes.append(code)
                    return super().exec_code(account=account, session_name=session_name, code=code, timeout_sec=timeout_sec, auto_create=auto_create)

            adapter = CaptureStartAdapter(accounts=accs_pro)
            app = create_app(
                config_override={
                    "engine_dir": str(fake_engine),
                    "jobs_dir": str(tdir / "jobs"),
                    "hotwords_file": str(tdir / "hotwords.txt"),
                },
                adapter_override=adapter,
            )
            app.state.job_mgr.poll_interval_sec = 0.01
            client = TestClient(app)

            r = client.post(
                "/api/a2t/jobs",
                json={
                    "files": [{"path": str(a1), "name": "hw.wav", "duration_sec": 30.0, "size_mb": 0.01}],
                    "mode": "pro",
                    "pro_gpu": "T4",
                    "asr_engine": "auto",
                    "hotwords": ["Google Colab", "FunASR Studio"],
                    "selected_accounts": ["pro_1"],
                },
            )
            self.assertEqual(r.status_code, 200)
            jid = r.json()["job"]["job_id"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                jr = client.get(f"/api/a2t/jobs/{jid}").json()["job"]
                if jr["status"] in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.02)
            self.assertTrue(captured_start_codes)
            expected_b64 = base64.b64encode("Google Colab\nFunASR Studio".encode("utf-8")).decode("ascii")
            self.assertIn(f"env['ASR_HOTWORDS_B64'] = '{expected_b64}'", captured_start_codes[0])
            self.assertIn("env['ASR_ENGINE'] = 'seaco'", captured_start_codes[0])

    def test_v120_remote_engines_contract_alignment(self) -> None:
        """Cross-repo contract test: verify all 3 colab-bridge engine scripts align on exts, B64 hotwords, and helpers."""
        import base64
        import importlib.util
        import os

        from modules.a2t.engine_bridge import SUPPORTED_MEDIA_EXTS as GUI_EXTS

        bridge_examples = Path(__file__).resolve().parents[2] / "colab-bridge" / "examples"
        if not bridge_examples.is_dir():
            self.skipTest("colab-bridge/examples not present in workspace")

        def _load_mod(name: str, path: Path):
            spec = importlib.util.spec_from_file_location(name, str(path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        b64_val = base64.b64encode("Google Colab\nSeACo Paraformer".encode("utf-8")).decode("ascii")
        old_env = {k: os.environ.get(k) for k in ("ASR_HOTWORDS_B64", "ASR_HOTWORDS", "ASR_HOTWORDS_FILE")}
        try:
            os.environ["ASR_HOTWORDS_B64"] = b64_val
            os.environ.pop("ASR_HOTWORDS", None)
            os.environ.pop("ASR_HOTWORDS_FILE", None)

            for mod_name, fname in (
                ("_test_funasr_eng", "funasr_transcribe.py"),
                ("_test_sherpa_eng", "sherpa_transcribe.py"),
                ("_test_qwen3_eng", "qwen3_asr_transcribe.py"),
            ):
                p = bridge_examples / fname
                self.assertTrue(p.is_file(), msg=f"Missing engine script: {p}")
                mod = _load_mod(mod_name, p)
                self.assertEqual(set(mod.SUPPORTED_MEDIA_EXTS), set(GUI_EXTS), msg=f"Ext mismatch in {fname}")
                hw = mod.load_hotwords_list()
                self.assertEqual(hw, ["Google Colab", "SeACo Paraformer"], msg=f"B64 hotwords mismatch in {fname}")
                if fname == "funasr_transcribe.py":
                    self.assertEqual(mod.resolve_engine("auto", "\n".join(hw)), "seaco")
                    self.assertEqual(mod.resolve_engine("auto", ""), "funasr")
                elif fname == "sherpa_transcribe.py":
                    self.assertEqual(mod.clean_sensevoice_text("<|zh|><|NEUTRAL|>你好世界"), "你好世界")
                    assigned = mod.assign_speakers_by_overlap(
                        [{"start_ms": 0, "end_ms": 3000, "text": "hello"}],
                        [{"start_ms": 0, "end_ms": 2500, "spk": "0"}, {"start_ms": 2600, "end_ms": 4000, "spk": "1"}],
                    )
                    self.assertEqual(assigned[0]["spk"], "0")
                elif fname == "qwen3_asr_transcribe.py":
                    ctx = mod.build_hotword_context(hw)
                    self.assertIn("Google Colab", ctx)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
