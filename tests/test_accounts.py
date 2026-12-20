from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class AccountSwitchTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        self.path = Path(self.directory) / "companion.sqlite3"
        self.settings = Settings(
            self.path, model_provider="mock", memory_extraction_enabled=False, summary_enabled=False,
        )

    @staticmethod
    def headers(account_id):
        return {"X-Account-Id": account_id}

    @staticmethod
    def send(client, session_id, text, account_id):
        response = client.post(
            f"/api/sessions/{session_id}/turns",
            headers=AccountSwitchTests.headers(account_id),
            json={"client_request_id": str(uuid4()), "user_text": text, "strategy_choice": "auto"},
        )
        return response

    def test_account_creation_switching_and_database_isolation(self):
        with TestClient(create_app(self.settings)) as client:
            accounts = client.get("/api/accounts").json()["data"]["accounts"]
            self.assertEqual([(item["id"], item["name"], item["is_default"]) for item in accounts],
                             [("default", "默认账号", True)])

            created = client.post("/api/accounts", json={"name": "演示新账号"})
            self.assertEqual(created.status_code, 201, created.text)
            account = created.json()["data"]["account"]
            self.assertTrue(account["id"].startswith("acc_"))
            self.assertEqual(account["name"], "演示新账号")
            account_path = Path(self.directory) / "accounts" / f"{account['id']}.sqlite3"
            self.assertTrue(account_path.exists())

            duplicate = client.post("/api/accounts", json={"name": "演示新账号"})
            self.assertEqual(duplicate.status_code, 409, duplicate.text)
            self.assertEqual(duplicate.json()["error"]["code"], "ACCOUNT_NAME_EXISTS")
            blank = client.post("/api/accounts", json={"name": "   "})
            self.assertEqual(blank.status_code, 422, blank.text)
            self.assertEqual(blank.json()["error"]["code"], "INVALID_ACCOUNT_NAME")

            default_session = client.post("/api/sessions", json={}).json()["data"]["session"]["id"]
            new_session = client.post(
                "/api/sessions", headers=self.headers(account["id"]), json={},
            ).json()["data"]["session"]["id"]
            self.assertEqual(
                [row["id"] for row in client.get("/api/sessions").json()["data"]["sessions"]],
                [default_session],
            )
            self.assertEqual(
                [row["id"] for row in client.get(
                    "/api/sessions", headers=self.headers(account["id"]),
                ).json()["data"]["sessions"]],
                [new_session],
            )
            self.assertEqual(
                client.get(f"/api/sessions/{default_session}", headers=self.headers(account["id"])).status_code,
                404,
            )

            self.assertEqual(self.send(client, default_session, "以后叫我小林。", "default").json()["data"]["turn"]["reply_kind"], "normal")
            self.assertEqual(self.send(client, new_session, "以后叫我小刚。", account["id"]).json()["data"]["turn"]["reply_kind"], "normal")
            default_storage = client.app.state.runtimes.get("default").storage
            new_storage = client.app.state.runtimes.get(account["id"]).storage
            self.assertEqual(
                [item["payload"]["fact_value"] for item in default_storage.list_memory_items()],
                ["小林"],
            )
            self.assertEqual(
                [item["payload"]["fact_value"] for item in new_storage.list_memory_items()],
                ["小刚"],
            )
            self.assertNotEqual(default_storage.path, new_storage.path)

            missing = client.get("/api/sessions", headers=self.headers("missing"))
            self.assertEqual(missing.status_code, 404, missing.text)
            self.assertEqual(missing.json()["error"]["code"], "ACCOUNT_NOT_FOUND")
            unsafe = client.get("/api/sessions", headers=self.headers("../companion"))
            self.assertEqual(unsafe.status_code, 404, unsafe.text)

        with TestClient(create_app(self.settings)) as client:
            accounts = client.get("/api/accounts").json()["data"]["accounts"]
            self.assertEqual([item["id"] for item in accounts], ["default", account["id"]])
            self.assertEqual(
                [row["id"] for row in client.get(
                    "/api/sessions", headers=self.headers(account["id"]),
                ).json()["data"]["sessions"]],
                [new_session],
            )


if __name__ == "__main__":
    unittest.main()
