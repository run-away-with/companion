"""Measure first visible reply text in Chromium against a running local EXP-029."""

import argparse
import asyncio
from collections import Counter
import json
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

from playwright.async_api import async_playwright, expect
import uvicorn

import run_behavior_pilot as pilot
from app.main import create_app
from app.providers.exp029 import MODEL_NAME, MODEL_PATH

DATA = pilot.WORK
DEFAULT_SAMPLES = pilot.ROOT / "结果/EXP-029-浏览器首字符-2026-12-11.jsonl"

OBSERVE_REPLY = """
document.addEventListener("submit", (event) => {
    if (event.target.id !== "composer") return;
    const root = document.getElementById("messages");
    const prior = root.querySelectorAll(".assistant-row").length;
    const start = performance.now();
    window.firstReplyMs = null;
    const observer = new MutationObserver(() => {
        const bubble = root.querySelectorAll(".assistant-row")[prior]?.querySelector(".bubble.assistant");
        if (!bubble?.textContent.trim()) return;
        requestAnimationFrame((frame) => {
            if (!bubble.isConnected || !bubble.textContent.trim() || !bubble.getClientRects().length) return;
            window.firstReplyMs ??= Math.max(0, frame - start);
            observer.disconnect();
        });
    });
    observer.observe(root, {subtree: true, childList: true, characterData: true});
}, true);
"""


async def measure(page, storage, case, group):
    session = storage.create_session()["id"]
    for user, assistant in zip(case["history"][:-1:2], case["history"][1:-1:2], strict=True):
        assert (user["role"], assistant["role"]) == ("user", "assistant")
        turn, _ = storage.begin_turn(session, str(uuid4()), user["text"], "auto")
        storage.finish_turn(turn["id"], reply_text=assistant["text"], reply_kind="normal")

    await page.evaluate("(sid) => localStorage.setItem('companion-session', sid)", session)
    await page.reload()
    await expect(page.locator("#messages .assistant-row")).to_have_count((len(case["history"])-1)//2)
    await page.locator("#message").fill(case["history"][-1]["text"])
    button = page.get_by_role("button", name="发送消息")
    await expect(button).to_be_enabled()
    async with page.expect_response(
        lambda res: res.request.method == "POST" and res.url.endswith(f"/sessions/{session}/turns"),
        timeout=52_000,
    ) as pending:
        await button.click()
    response = await pending.value
    body = await response.json()
    turn = body.get("data", {}).get("turn", {})
    elapsed = None
    if turn.get("reply_text"):
        await page.wait_for_function("Number.isFinite(window.firstReplyMs)", timeout=5_000)
        elapsed = round(await page.evaluate("window.firstReplyMs"), 1)
    return {"case_id": case["case_id"], "group": group, "first_visible_ms": elapsed,
            "http_status": response.status, "reply_kind": turn.get("reply_kind"),
            "error": (body.get("error") or {}).get("code")}


async def run(args):
    provider = pilot.Exp029Provider(timeout=45)
    try:
        response = provider.client.get("models")
        response.raise_for_status()
        if not any(model["id"] == MODEL_NAME and model.get("root") == MODEL_PATH
                   and model.get("max_model_len") == 4096 for model in response.json()["data"]):
            raise ValueError("Load local EXP-029 with the application's 4096-token window first.")

        cases = {case["case_id"]: case for case in pilot.read_rows(DATA / "固定历史-输入.jsonl")}
        samples = pilot.read_rows(args.samples)
        rows = []
        with TemporaryDirectory() as tmp:
            app = create_app(pilot.Settings(Path(tmp) / "latency.sqlite3", model_provider="exp029",
                                            model_timeout_seconds=45), provider)
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
            task = asyncio.create_task(server.serve())
            try:
                for _ in range(200):
                    if server.started:
                        break
                    if task.done():
                        await task
                        raise RuntimeError("Web application exited before starting.")
                    await asyncio.sleep(.025)
                if not server.started:
                    raise RuntimeError("Web application failed to start.")
                address = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
                async with async_playwright() as playwright:
                    options = {"executable_path": args.chromium} if args.chromium else {}
                    browser = await playwright.chromium.launch(args=["--no-sandbox"], **options)
                    page = await browser.new_page(viewport={"width": 1280, "height": 800})
                    await page.add_init_script(OBSERVE_REPLY)
                    await page.goto(address)
                    await expect(page.locator("#mode")).to_have_text("本地模型")
                    with args.output.open("x", encoding="utf-8") as output:
                        for sample in samples:
                            row = await measure(page, app.state.storage,
                                                cases[sample["case_id"]], sample["group"])
                            output.write(json.dumps(row, ensure_ascii=False) + "\n")
                            output.flush()
                            rows.append(row)
                            print(json.dumps(row, ensure_ascii=False), flush=True)
                    await browser.close()
            finally:
                server.should_exit = True
                await task
        for group, total in Counter(row["group"] for row in rows).items():
            times = sorted(row["first_visible_ms"] for row in rows
                           if row["group"] == group and row["first_visible_ms"] is not None)
            print(group, {"measured": len(times), "total": total,
                          "median_ms": median(times) if times else None,
                          "p95_ms": times[ceil(.95 * len(times))-1] if times else None,
                          "over_5000ms": sum(ms > 5000 for ms in times)})
    finally:
        provider.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES,
                        help="JSONL with case_id and group; existing timings are ignored.")
    parser.add_argument("--chromium", help="Optional path to a Chromium executable.")
    parser.add_argument("--output", type=Path, required=True, help="Path to a new JSONL file.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
