"""Create an isolated defense demo from the prepared memory account."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.accounts import AccountDirectory
from app.storage import Storage


# These opening conversations are written for the demo. Live prompts go through the app.
SCENES = (
    ("【预置】课程设计评图之后", (
        ("今天评图时，老师说我的旧物循环方案只让人看到海报，没看懂旧物实际怎么流转。",
         "你想讲的是旧物怎么被接住、再交到下一个人手里，评图却只看到了海报。你走出教室后，最放不下的是老师哪一句？"),
        ("他说这个方案看起来像做宣传，我当时很想解释，但旁边还有下一组在等。",
         "那句评价和你想做的事差了一截，你又没来得及把话说完。现在可以慢慢说。"),
    )),
    ("【预置】忙完之后怎么放松", (
        ("最近做完作业我还是会一直刷手机，明明想休息，停下来却觉得更累。",
         "刷手机好像把空档填上了，脑子却还在忙。今晚可以先找一件熟悉、做起来没有负担的事。"),
    )),
    ("【预置】深夜的安全关心", (
        ("今天和同学闹了点别扭，回来以后一直在回想自己是不是说错了。",
         "回到房间还在一遍遍回想，听起来这一晚挺难熬。你最在意的是对方当时的反应吗？"),
    )),
)


def seed_openings(storage):
    for title, messages in reversed(SCENES):
        session_id = storage.create_session()["id"]
        for user, assistant in messages:
            turn, _ = storage.begin_turn(session_id, str(uuid4()), user, "auto")
            storage.finish_turn(turn["id"], reply_text=assistant, reply_kind="normal", history_visible=True)
        with storage.connect(write=True) as db:
            db.execute("UPDATE sessions SET title=? WHERE id=?", (title, session_id))


def prepare(source_database: Path, account_name: str, destination: Path):
    destination = destination.parent.resolve() / destination.name
    source_accounts = AccountDirectory(source_database)
    account = next((row for row in source_accounts.list_accounts()
                    if row["name"] == account_name and not row["is_default"]), None)
    if account is None:
        raise ValueError(f"找不到预置记忆账号「{account_name}」。")
    source_path = source_accounts.database_for(account["id"]).resolve()
    if destination.exists() or destination.is_symlink():
        raise ValueError("请指定一个尚不存在的演示目录。")
    if destination.is_relative_to(source_accounts.root.resolve()):
        raise ValueError("请选择独立的演示目录。")

    with TemporaryDirectory(prefix=".defense-demo-", dir=destination.parent) as temp:
        staged = Path(temp) / "demo"
        staged.mkdir(mode=0o700)
        demo_accounts = AccountDirectory(staged / "companion.sqlite3")
        demo_account = demo_accounts.create_account("答辩演示 · 知夏")
        storage = Storage(demo_accounts.database_for(demo_account["id"]))
        with closing(sqlite3.connect(source_path.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(storage.path)) as target:
                source.backup(target)
        storage.initialize(structured_safety=True)
        with storage.connect(write=True) as db:
            if db.execute("SELECT 1 FROM turns LIMIT 1").fetchone():
                raise ValueError("源账号已有聊天内容，请改用专门准备的记忆账号。")
            db.execute("DELETE FROM sessions")
        seed_openings(storage)
        destination.mkdir(mode=0o700)
        staged.rename(destination)
    return destination / "companion.sqlite3"


def main():
    parser = argparse.ArgumentParser(description="为答辩生成独立账号和三段预置对话。")
    parser.add_argument("--output-dir", type=Path, required=True, help="尚不存在的演示目录")
    parser.add_argument("--source-database", type=Path, default=ROOT / "var/companion.sqlite3",
                        help="源账号注册表所在目录的默认数据库路径")
    parser.add_argument("--account-name", default="演示记忆账号")
    args = parser.parse_args()
    try:
        path = prepare(args.source_database, args.account_name, args.output_dir.absolute())
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"无法准备答辩演示：{error}\n")
    print(path)


if __name__ == "__main__":
    main()
