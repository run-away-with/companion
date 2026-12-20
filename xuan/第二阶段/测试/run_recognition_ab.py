"""Compare the stage-one and companion prompts on the same validation cases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
import sys
from time import monotonic

import httpx

from build_source_benchmark import OUT, ROOT, read_rows, score

sys.path.insert(0, str(ROOT.parent / "companion_web"))
from app.contracts import ModelRequest
from app.persona import load_persona
from app.providers.exp029 import Exp029Provider, MAX_TOKENS, MODEL_NAME, MODEL_PATH, parse_completion
from app.providers.exp029_prompt import build_exp029_messages, render_messages
from app.strategy import route_strategy

CONDITION_FIELDS = ("response_text", "emotion_label", "user_profile", "memory_refs")


def make_messages(history, persona):
    recent, user_text = history[:-1], history[-1]["text"]
    strategy = route_strategy("auto", user_text, [], recent)
    request = ModelRequest(persona, strategy.name, recent, user_text, [], strategy.instruction)
    variants = {"A": render_messages(history), "B": build_exp029_messages(request)}
    if variants["A"][1] != variants["B"][1]:
        raise ValueError("A/B must send identical transcript text.")
    return variants


def fit_both(history, provider, persona):
    kept = history
    while kept:
        variants = make_messages(kept, persona)
        budgets = {key: provider.count_prompt_tokens(messages) for key, messages in variants.items()}
        if all(count + MAX_TOKENS <= limit for count, limit in budgets.values()):
            return variants, {key: value[0] for key, value in budgets.items()}, len(history) - len(kept)
        kept = kept[2:] if len(kept) > 2 else []
    return None, {}, len(history) - 1


def predict(provider, messages, prompt_tokens):
    text, finish, usage = provider.complete(messages)
    payload = parse_completion(text)
    reported = usage.get("prompt_tokens")
    if reported is not None and prompt_tokens != reported:
        raise ValueError("Token-count endpoint and generation disagree.")
    return {**{field: payload.get(field) for field in CONDITION_FIELDS},
            "finish_reason": finish, "json_parsed": bool(payload),
            "input_tokens": prompt_tokens, "output_tokens": usage.get("completion_tokens")}


def compare(pair, provider, persona):
    index, case = pair
    case_id, history = case["case_id"], case["history"]
    if not history or history[-1]["role"] != "user":
        raise ValueError(f"Invalid validation input: {case_id}")
    try:
        variants, counts, removed = fit_both(history, provider, persona)
    except (httpx.HTTPError, TimeoutError) as error:
        return {"case_id": case_id, "history_messages_removed": 0,
                **{key: {"error": "tokenize_" + type(error).__name__} for key in ("A", "B")}}
    out = {"case_id": case_id, "history_messages_removed": removed}
    if variants is None:
        out.update({key: {"error": "input_over_budget"} for key in ("A", "B")})
        return out
    order = ("A", "B") if index % 2 == 0 else ("B", "A")
    for key in order:
        try:
            out[key] = predict(provider, variants[key], counts[key])
        except (httpx.TransportError, TimeoutError):
            try:
                out[key] = predict(provider, variants[key], counts[key])
            except (httpx.HTTPError, TimeoutError) as error:
                out[key] = {"error": type(error).__name__}
        except httpx.HTTPStatusError as error:
            out[key] = {"error": f"http_{error.response.status_code}"}
    return out


def summarize(results, truth, manifest):
    summary = {}
    for key in ("A", "B"):
        outputs = [{"case_id": row["case_id"], **row[key]} for row in results]
        scores = score(truth, manifest, outputs)
        summary[key] = {
            **{metric: scores[metric] for metric in ("total", "missing", "emotion_accuracy",
                "emotion_macro_f1", "profile_exact", "valid_format_rate", "profile_by_dimension")},
            "finish_reasons": dict(Counter(row.get("finish_reason") for row in outputs)),
            "invalid_json": sum(not row.get("json_parsed") for row in outputs),
            "errors": dict(Counter(row["error"] for row in outputs if row.get("error"))),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=40)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    inputs = read_rows(OUT / "识别输入-val.jsonl")
    truth = read_rows(OUT / "识别真值-val.jsonl")
    manifest = json.loads((OUT / "清单.json").read_text())["recognition"]["val"]
    if [record["case_id"] for record in inputs] != [record["case_id"] for record in truth]:
        raise ValueError("Validation input and reference IDs do not match.")
    persona = load_persona()
    provider = Exp029Provider(timeout=180)
    began = monotonic()
    try:
        res = provider.client.get("models")
        res.raise_for_status()
        if not any(row["id"] == MODEL_NAME and row.get("root") == MODEL_PATH for row in res.json()["data"]):
            raise ValueError("The local model does not match the EXP-029 weights.")
        results = []
        with args.output.open("x", encoding="utf-8") as output, ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, result in enumerate(pool.map(lambda pair: compare(pair, provider, persona), enumerate(inputs)), 1):
                output.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                results.append(result)
                if i % 50 == 0 or i == len(inputs):
                    output.flush()
                    print(f"{i}/{len(inputs)} paired cases, {monotonic() - began:.1f}s", flush=True)
        assert len(results) == len(truth)
        print(json.dumps({"scores": summarize(results, truth, manifest),
                          "cropped_cases": sum(r["history_messages_removed"] > 0 for r in results),
                          "seconds": round(monotonic() - began, 1)}, ensure_ascii=False), flush=True)
    finally:
        provider.close()


if __name__ == "__main__":
    main()
