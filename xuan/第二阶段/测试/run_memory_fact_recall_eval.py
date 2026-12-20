"""Compare current fact retrieval with lexical alternatives in a disposable database."""

import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "companion_web"))

from app.memory import MemoryService
from app.storage import Storage

FACTS = [
    ("我正在设计星图项目的封面", ["星图", "封面"]),
    ("我在准备日语能力考试", ["日语", "考试"]),
    ("我家猫叫豆包", ["豆包", "猫"]),
    ("我准备考研", ["考研", "研究生"]),
    ("我周末在练摄影", ["摄影", "构图"]),
    ("我的导师叫林老师", ["导师", "林老师"]),
    ("我在学习 Python 编程", ["Python", "编程"]),
    ("我在排练民谣乐队", ["民谣", "乐队", "排练"]),
]
QUERIES = [
    ("星图进展怎么样", [0]), ("这个封面选什么颜色", [0]), ("星图项目和日语考试撞期了", [0, 1]),
    ("聊聊我养的猫", [2]), ("豆包吃什么", [2]), ("准备研究生复试怎么练", [3]),
    ("帮我规划日语复习", [1]), ("摄影怎么构图", [4]), ("要不要问林老师", [5]),
    ("导师要发邮件", [5]), ("Python 编程有什么建议", [6]), ("民谣乐队要排练", [7]),
    ("节假日天气如何", []), ("最近睡得好吗", []), ("工作好忙了", []),
    ("今天都在吃饭", []), ("帮朋友看份简历", []), ("心情不太好", []),
    ("想聊聊音乐节", []), ("这几天有点累", []),
]


def main():
    rows = []
    with TemporaryDirectory() as directory, sqlite3.connect(":memory:") as fts:
        storage = Storage(Path(directory) / "eval.sqlite3")
        storage.initialize()
        session_id = storage.create_session()["id"]
        fts.execute("CREATE VIRTUAL TABLE facts USING fts5(text, tokenize='trigram')")
        ids = {}
        for i, (fact, terms) in enumerate(FACTS):
            item = storage.create_memory_item("personal_fact", {"subtype": "general", "fact_value": fact})
            ids[item["id"]] = i
            with storage.connect(write=True) as db:
                db.execute("UPDATE memory_items SET retrieval_terms=? WHERE memory_id=?",
                           (json.dumps(terms, ensure_ascii=False), item["id"]))
            fts.execute("INSERT INTO facts(rowid, text) VALUES (?, ?)", (i+1, " ".join((fact, *terms))))
        service = MemoryService(storage)
        for query, expected in QUERIES:
            cues = sorted((i for i, (_, terms) in enumerate(FACTS)
                           if any(len(term) >= 2 and term.casefold() in query.casefold() for term in terms)))
            grams = sorted({query[i:i+3] for i in range(len(query) - 2) if query[i:i+3].isalnum()})
            fts_hits = []
            if grams:
                expression = " OR ".join('"' + gram + '"' for gram in grams)
                fts_hits = [i-1 for (i,) in fts.execute(
                    "SELECT rowid FROM facts WHERE facts MATCH ? ORDER BY bm25(facts) LIMIT 3", (expression,),
                )]
            production = [ids[item["memory_id"]] for item in service.recall_memories(session_id, query, [])
                          if item.get("memory_id") in ids]
            hybrid = list(dict.fromkeys([*cues, *(index for index in production if index in fts_hits)]))[:3]
            rows.append(dict(query=query, expected=expected, cue=cues[:3], production=production,
                             fts=fts_hits, cue_plus_agreement=hybrid))
    stats = {}
    for method in ("cue", "production", "fts", "cue_plus_agreement"):
        hit = sum(len(set(row["expected"]) & set(row[method])) for row in rows)
        returned = sum(len(row[method]) for row in rows)
        total = sum(len(row["expected"]) for row in rows)
        stats[method] = {"tp": hit, "fp": returned-hit, "fn": total-hit,
                         "exact": sum(set(row["expected"]) == set(row[method]) for row in rows),
                         "precision_at_3": round(hit / max(1, returned), 3),
                         "recall_at_3": round(hit / total, 3)}
    out = ROOT / "结果" / "记忆重构验收" / "普通事实召回.json"
    out.write_text(json.dumps({"facts": FACTS, "statistics": stats, "rows": rows},
                              ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
