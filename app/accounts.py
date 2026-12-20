from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

from app.contracts import AppError

DEFAULT_ACCOUNT_ID = "default"
DEFAULT_ACCOUNT_NAME = "默认账号"
ACCOUNT_ID_PATTERN = re.compile(r"^[a-z0-9_-]{1,64}$")


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class AccountDirectory:
    """维护账号注册表，并把每个账号映射到独立的 SQLite 文件。"""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.root = self.database_path.parent / "accounts"
        self.registry_path = self.root / "accounts.json"
        self._lock = Lock()

    def _read(self) -> list[dict]:
        if not self.registry_path.exists():
            return []
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        entries = []
        for item in data:
            if not isinstance(item, dict):
                continue
            account_id = item.get("id")
            name = item.get("name")
            if (isinstance(account_id, str) and ACCOUNT_ID_PATTERN.fullmatch(account_id)
                    and account_id != DEFAULT_ACCOUNT_ID and isinstance(name, str) and name.strip()):
                entries.append({
                    "id": account_id,
                    "name": name.strip(),
                    "created_at": item.get("created_at") or timestamp(),
                })
        return entries

    def _write(self, entries: list[dict]):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        temporary = self.registry_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, self.registry_path)

    def _default_created_at(self) -> str:
        try:
            return datetime.fromtimestamp(self.database_path.stat().st_ctime, timezone.utc).isoformat()
        except OSError:
            return timestamp()

    @staticmethod
    def _public(entry: dict, *, is_default: bool = False) -> dict:
        return {**entry, "is_default": is_default}

    def list_accounts(self) -> list[dict]:
        with self._lock:
            entries = self._read()
        accounts = [self._public({
            "id": DEFAULT_ACCOUNT_ID,
            "name": DEFAULT_ACCOUNT_NAME,
            "created_at": self._default_created_at(),
        }, is_default=True)]
        accounts.extend(self._public(entry) for entry in entries)
        return accounts

    def create_account(self, name: str) -> dict:
        clean = (name or "").strip()
        if not clean:
            raise AppError(422, "INVALID_ACCOUNT_NAME", "请输入账号名称。")
        if len(clean) > 30:
            raise AppError(422, "INVALID_ACCOUNT_NAME", "账号名称最多 30 个字符。")
        with self._lock:
            entries = self._read()
            if clean == DEFAULT_ACCOUNT_NAME or any(entry["name"] == clean for entry in entries):
                raise AppError(409, "ACCOUNT_NAME_EXISTS", "已经有同名账号了。")
            entry = {"id": "acc_" + uuid4().hex[:10], "name": clean, "created_at": timestamp()}
            self._write([*entries, entry])
        return self._public(entry)

    def database_for(self, account_id: str) -> Path:
        if not account_id or account_id == DEFAULT_ACCOUNT_ID:
            return self.database_path
        if not ACCOUNT_ID_PATTERN.fullmatch(account_id):
            raise AppError(404, "ACCOUNT_NOT_FOUND", "找不到这个账号。")
        with self._lock:
            entries = self._read()
        if not any(entry["id"] == account_id for entry in entries):
            raise AppError(404, "ACCOUNT_NOT_FOUND", "找不到这个账号。")
        return self.root / f"{account_id}.sqlite3"
