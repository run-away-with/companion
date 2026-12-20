"""Run fixed-history baseline fixtures against the local EXP-029 server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import monotonic

from evaluate import ROOT, load_cases, score_model

sys.path.insert(0, str(ROOT.parent / "companion_web"))
from app.providers.exp029 import DEFAULT_URL, Exp029Provider, MAX_TOKENS, MODEL_NAME, MODEL_PATH, parse_completion, render_messages


def run_case(case, provider):
    started = monotonic()
    row = {"case_id": case["case_id"]}
    try:
        text, finish, usage = provider.complete(render_messages(case["history"]))
    except Exception as error:
        row["request_error"] = type(error).__name__
    else:
        row["finish_reason"] = finish
        row["completion_tokens"] = usage.get("completion_tokens")
        parsed = parse_completion(text)
        row.update({field: parsed.get(field) for field in ("response_text", "emotion_label", "user_profile", "memory_refs")})
        if not parsed:
            row["parse_error"] = True
            row["raw_output"] = text
    row["local_request_ms"] = round((monotonic() - started) * 1000, 2)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    model_cases = [case for case in load_cases(ROOT / "数据集") if case["mode"] == "model"]
    cases = model_cases[: args.limit] if args.limit else model_cases
    provider = Exp029Provider(args.url, timeout=120)
    started = monotonic()
    try:
        health = provider.client.get("models")
        health.raise_for_status()
        if MODEL_NAME not in {row["id"] for row in health.json()["data"]}:
            raise ValueError("The local server has not loaded exp029.")
        with ThreadPoolExecutor(max_workers=args.workers) as workers, args.output.open("w", encoding="utf-8") as output:
            outputs = []
            for index, result in enumerate(workers.map(lambda case: run_case(case, provider), cases), 1):
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                outputs.append(result)
                if index % 10 == 0 or index == len(cases):
                    print(f"{index}/{len(cases)}", flush=True)
    finally:
        provider.close()

    report = score_model(cases, args.output)
    report["run"] = {
        "provider": MODEL_NAME, "weight_path": MODEL_PATH, "attempted_cases": len(cases),
        "dataset_version": cases[0]["version"], "hardware": "RTX 4090 24 GB",
        "workers": args.workers, "temperature": 0, "enable_thinking": False,
        "max_output_tokens": MAX_TOKENS, "total_wall_seconds": round(monotonic() - started, 2),
        "request_errors": sum("request_error" in case for case in outputs),
        "parse_errors": sum(case.get("parse_error", False) for case in outputs),
        "length_stops": sum(case.get("finish_reason") == "length" for case in outputs),
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("run", "visible_response", "structured_output", "fact_case_pass", "redline_signal")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
