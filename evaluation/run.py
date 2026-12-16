"""Run every evaluation query through your trained pipeline and save the results as JSONL."""

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from common import ROOT, case_hash, load_queries


def main():
    """Route every evaluation query through the submission and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "queries.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results.jsonl")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--submission",
        type=Path,
        default=ROOT.parent,
        help="Project folder containing scripts/ and output/models/",
    )
    args = parser.parse_args()
    cases = load_queries(args.queries)
    if args.output.exists():
        parser.error(
            "Output already exists; use --output with a new filename to preserve earlier runs"
        )
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not (args.submission / "scripts/routing_and_eval.py").is_file():
        parser.error("--submission must contain scripts/routing_and_eval.py")
    sys.path.insert(0, str(args.submission.resolve() / "scripts"))

    # Evaluation uses cached artifacts and must not silently download or use fallbacks.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import routing_and_eval as router
    import torch
    from utils import MODELS_DIR, set_seed

    torch.set_num_threads(args.threads)
    set_seed(42)
    if not (MODELS_DIR / "qwen_lora/adapter_model.safetensors").exists():
        raise RuntimeError("Trained Qwen LoRA adapter missing")
    if router.load_distilbert()[0] is None:
        raise RuntimeError("Trained DistilBERT missing")
    router._CREDIT_MODEL = router.load_credit_model(router.CREDIT_MODEL_DIR)
    if router._CREDIT_MODEL is None:
        raise RuntimeError("Trained credit model missing")
    if router.load_qwen()[0] is None:
        raise RuntimeError("Qwen could not be loaded from cache; evaluation aborted")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "started_at": datetime.now(UTC).isoformat(),
        "device": str(next(router._QWEN_MODEL.parameters()).device),
        "torch_version": torch.__version__,
        "threads": args.threads,
        "queries": str(args.queries.resolve()),
        "max_new_tokens": 512,
        "submission": str(args.submission.resolve()),
        "decoding": "greedy",
        "model_directory": str(MODELS_DIR),
        "model_files": {
            str(p.relative_to(MODELS_DIR)): {
                "size": p.stat().st_size,
                "mtime_ns": p.stat().st_mtime_ns,
            }
            for p in MODELS_DIR.rglob("*")
            if p.is_file() and "checkpoint-" not in str(p)
        },
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    with args.output.open("x") as output:
        for index, case in enumerate(cases, 1):
            started = time.perf_counter()
            row = {
                "id": case["id"],
                "case_hash": case_hash(case),
                "query": case["query"],
            }
            try:
                # route() gets only the query, exactly as in production.
                row["result"] = router.route(case["query"])
                row["error"] = None
            except Exception as exc:  # noqa: BLE001 — record any routing failure and keep evaluating
                row.update(result={}, error=f"{type(exc).__name__}: {exc}")
            elapsed = time.perf_counter() - started
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            result = row["result"]
            print(
                f"{index:02}/{len(cases)} {case['id']}: {result.get('intent', 'ERROR')} "
                f"-> {result.get('destination', row['error'])} ({elapsed:.1f}s)",
                flush=True,
            )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
