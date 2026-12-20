"""Probe the existing memory executor in a disposable SQLite database."""

from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app import memory_repository as repo
from app.storage import Storage, timestamp


def main():
    results = []
    with TemporaryDirectory() as tmp:
        store = Storage(Path(tmp) / "rules.sqlite3")
        store.initialize()
        session = store.create_session()["id"]

        def turn(text):
            row, _ = store.begin_turn(session, str(uuid4()), text, "listen")
            store.finish_turn(row["id"], reply_kind="normal", reply_text="收到。")
            return row["id"]

        now = timestamp()
        tid = turn("以后不要记录我的备考。")
        with store.connect(write=True) as db:
            repo.write_semantic_fact(db, "exam", "注会", now)
            assert repo.block_scope(db, "exam", tid, now)
            assert repo.scope_blocked(db, "exam")
            assert repo.semantic_fact_value(db, "exam") is None
            assert not repo.register_pending(db, "personal_fact", {"fact_value": "注会"}, tid,
                                             [(tid, "我在备考注会")], now, check_revision=False)
            results.append("scope_block_clears_existing_and_refuses_future_candidate")
            repo.allow_scope(db, "exam", now)
            assert not repo.scope_blocked(db, "exam")
            assert repo.semantic_fact_value(db, "exam") is None
            assert repo.register_pending(db, "personal_fact", {"fact_value": "法考"}, tid,
                                         [(tid, "我在备考法考")], now, check_revision=False)
            results.append("scope_allow_enables_next_write_without_restoring_old_content")

        tid = turn("删除我的那段记忆。")
        with store.connect(write=True) as db:
            before = db.total_changes
            assert repo.apply_supported_memory_operation(db, tid, now, "clarify_delete", None)
            assert db.total_changes == before
            assert "具体" in repo.apply_supported_memory_operation(db, tid, now, "clarify_save", None)
            assert db.total_changes == before
            results.append("clarification_has_no_side_effect")

        tid = turn("请记住我喜欢猫。")
        with store.connect(write=True) as db:
            repo.apply_supported_memory_operation(db, tid, now, "profile", "pets")
            row = repo.find_profile(db, "interests", "pets")
            assert row["status"] == "active"
            assert repo.get_confidence(db, row["memory_id"]) == repo.ACTIVATION_THRESHOLD
            results.append("explicit_pet_interest_uses_existing_profile_memory")

        store.update_preference("listen")
        with store.connect(write=True) as db:
            repo.record_batch(db, ["exam"])
            assert repo.delete_last_preference(db, now) == repo.AMBIGUOUS_DELETE
            assert repo.preference_row(db)["value"] == "listen"
            repo.record_batch(db, ["preferred_strategy"])
            assert repo.delete_last_preference(db, now) != repo.AMBIGUOUS_DELETE
            assert repo.preference_row(db) is None
            results.append("latest_deletion_requires_batch_and_matching_version")

    path = ROOT / "结果" / "规则入口收敛" / "执行探针.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mode":"existing_executor_temporary_sqlite","passed":results}, ensure_ascii=False, indent=2)+"\n")
    print(results)


if __name__ == "__main__":
    main()
