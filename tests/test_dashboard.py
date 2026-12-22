from pathlib import Path
import threading
from tempfile import TemporaryDirectory
import time
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.inference_admission import InferenceAdmission
from app.main import create_app
from app.observability import LiveBoard
from app.providers.base import ModelResult


class ObserverProvider:
    segment_capable = False

    def generate(self, request):
        return ModelResult("我在听，你慢慢说。")


class DashboardTests(unittest.TestCase):
    def test_live_board_tracks_turn_and_calls(self):
        board = LiveBoard()
        board.begin_turn("turn-1", "session-1", "你好")
        board.record_safety(
            "turn-1", detection={"route": "normal"}, state_before="normal",
            question_before=None, model_attempted=False, model_evidence=None,
            base_action="normal", base_reason="normal", action="normal", reason="normal",
            reply_key=None, proposed_state=None, pending_question=None, allow_generation=True,
        )
        board.record_plan("turn-1", strategy="listen", source="default", memories=[{"id": "memory-1"}])
        board.mark_generation("turn-1")
        board.finish_stage("turn-1", reply_kind="normal", completion="normal", template=False, reply_text="回复")
        board.complete_turn("turn-1", {"reply_kind": "normal", "strategy": "listen", "accessed_memory_ids": ["memory-1"]})

        call_id = board.begin_call("extraction", "记忆提取", "提取 · personal_fact", "turn-1", status="waiting")
        board.mark_call_running(call_id)
        board.end_call(call_id, ok=True)

        snapshot = board.snapshot()
        self.assertEqual(snapshot["highlight_memory_ids"], ["memory-1"])
        self.assertEqual(snapshot["traces"][0]["stages"][0]["status"], "done")
        self.assertEqual(snapshot["traces"][0]["stages"][3]["meta"]["count"], 1)
        self.assertEqual(snapshot["calls"]["recent"][0]["category"], "extraction")
        self.assertEqual(snapshot["calls"]["active"], [])

    def test_admission_observer_marks_waiting_then_running(self):
        board = LiveBoard()
        admission = InferenceAdmission(1, observer=board)
        self.assertTrue(admission.try_foreground())
        entered = threading.Event()
        release = threading.Event()

        def work():
            with admission.background(time.monotonic() + 2.0, category="summary", label="会话摘要"):
                entered.set()
                release.wait(2.0)

        worker = threading.Thread(target=work)
        worker.start()
        deadline = time.monotonic() + 1.0
        waiting = []
        while time.monotonic() < deadline:
            waiting = board.snapshot()["calls"]["active"]
            if waiting:
                break
            time.sleep(0.01)
        self.assertEqual(waiting[0]["status"], "waiting")
        self.assertEqual(waiting[0]["category"], "summary")
        admission.finish_foreground()
        self.assertTrue(entered.wait(1.0))
        active = board.snapshot()["calls"]["active"]
        self.assertEqual(active[0]["status"], "running")
        release.set()
        worker.join(1.0)
        self.assertEqual(board.snapshot()["calls"]["recent"][0]["category"], "summary")

    def test_dashboard_live_is_read_only_snapshot_of_conversation(self):
        directory = self.enterContext(TemporaryDirectory())
        app = create_app(Settings(Path(directory) / "test.sqlite3"), ObserverProvider())
        with TestClient(app) as client:
            session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
            response = client.post(f"/api/sessions/{session}/turns", json={
                "client_request_id": str(uuid4()), "user_text": "今天想和你聊聊天",
            })
            self.assertEqual(response.status_code, 200, response.text)
            before = app.state.storage.list_memory_items()
            live = client.get("/api/dashboard/live")
            self.assertEqual(live.status_code, 200, live.text)
            data = live.json()["data"]
            self.assertEqual(data["read_only_notice"], "只读观测 · 不修改任何记忆与会话")
            self.assertEqual(data["account"]["id"], "default")
            self.assertEqual(data["memory"]["stats"]["total"], len(before))
            self.assertEqual(len(data["pipeline"]["traces"]), 1)
            trace = data["pipeline"]["traces"][0]
            self.assertEqual(trace["decision"]["action"], "normal")
            self.assertEqual(len(trace["stages"]), 7)
            self.assertEqual(trace["status"], "completed")
            categories = {lane["category"] for lane in data["calls"]["lanes"]}
            self.assertEqual(categories, {"reply", "safety_reply", "safety_check", "extraction", "summary"})
            self.assertTrue(any(item["category"] == "reply" for item in data["calls"]["recent"]))
            self.assertEqual(app.state.storage.list_memory_items(), before)
            page = client.get("/board.html")
            self.assertEqual(page.status_code, 200)
            self.assertIn("小伴 · 对话观测", page.text)


if __name__ == "__main__":
    unittest.main()
