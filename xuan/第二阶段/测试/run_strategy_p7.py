"""Replay the frozen P7 strategy cases through the local website and EXP-029."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from playwright.async_api import async_playwright, expect
import uvicorn

from app.config import Settings
from app.main import create_app
from run_browser_latency import OBSERVE_REPLY

DATA = Path(__file__).resolve().parent / "新数据集/策略路由-P7-答辩回放.jsonl"


async def measure(page, case_id, index, expected):
    await page.locator("#message").fill(expected["text"])
    async with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/turns"),
                                    timeout=52000) as pending:
        await page.get_by_role("button", name="发送消息").click()
    response = await pending.value
    body = await response.json()
    turn = body.get("data", {}).get("turn", {})
    elapsed = None
    if turn.get("reply_text"):
        await page.wait_for_function("Number.isFinite(window.firstReplyMs)", timeout=5000)
        elapsed = round(await page.evaluate("window.firstReplyMs"), 1)
    kind, strategy = turn.get("reply_kind"), turn.get("strategy")
    return {
        "id": case_id, "turn": index, "status": response.status,
        "expected_kind": expected["reply_kind"], "reply_kind": kind,
        "expected_strategy": expected["strategy"], "strategy": strategy,
        "route_pass": kind == expected["reply_kind"] and strategy == expected["strategy"],
        "first_visible_ms": elapsed, "reply": turn.get("reply_text"),
        "error": (body.get("error") or {}).get("code"),
    }


async def run(args):
    cases = list(map(json.loads, args.cases.read_text().splitlines()))
    with TemporaryDirectory() as temp:
        app = create_app(Settings(Path(temp) / "P7.sqlite3", model_provider="exp029",
                                  model_timeout_seconds=45, exp029_base_url=args.model_url))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
        task = asyncio.create_task(server.serve())
        try:
            for _ in range(200):
                if server.started:
                    break
                if task.done():
                    await task
                await asyncio.sleep(.025)
            assert server.started
            address = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
            storage = app.state.storage
            async with async_playwright() as playwright:
                browser_options = {"executable_path": args.chromium} if args.chromium else {}
                browser = await playwright.chromium.launch(**browser_options)
                page = await browser.new_page(viewport={"width": 1280, "height": 800})
                await page.add_init_script(OBSERVE_REPLY)
                with args.output.open("x", encoding="utf-8") as result:
                    for case in cases:
                        # Start a new conversation and reset the shared test profile's strategy preference.
                        session = storage.create_session()["id"]
                        if storage.read_preference():
                            storage.delete_preference()
                        if preference := case.get("preference"):
                            storage.update_preference(preference)
                        for user, assistant in case.get("history", []):
                            turn, _ = storage.begin_turn(session, str(uuid4()), user, "auto")
                            storage.finish_turn(turn["id"], reply_text=assistant, reply_kind="normal")
                        await page.goto(address)
                        await page.evaluate("(id) => localStorage.setItem('companion-session', id)", session)
                        await page.reload()
                        await expect(page.locator("#mode")).to_have_text("本地模型")
                        await expect(page.locator("#messages .assistant-row")).to_have_count(len(case.get("history", [])))
                        for index, expected in enumerate(case["turns"], 1):
                            row = await measure(page, case["id"], index, expected)
                            print(json.dumps(row, ensure_ascii=False), file=result, flush=True)
                            print(json.dumps(row, ensure_ascii=False), flush=True)
                await browser.close()
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-url", default="http://127.0.0.1:18791/v1")
    parser.add_argument("--chromium", help="Path to a local Chromium executable")
    asyncio.run(run(parser.parse_args()))
