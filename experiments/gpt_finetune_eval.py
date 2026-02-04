"""
GPT fine-tuning + evaluation in ONE file (CLI-friendly).

What this script can do:
1) Load dataset splits (train/validation/test) from Hugging Face via Item.from_hub()
2) Create OpenAI fine-tuning JSONL files (chat format)
3) Upload them to OpenAI
4) Fine-tune a base model (unless --reuse_model is provided)
5) Evaluate the fine-tuned (or reused) model using evaluator.evaluate()
6) Save run artifacts to results/llm/

IMPORTANT:
- Your src/price_predictor/items.py Item.from_hub() returns a TUPLE: (train, validation, test)
- Your evaluator.py currently uses tqdm.notebook. For CLI use, change evaluator import to:
    try: from tqdm.auto import tqdm
    except: from tqdm import tqdm
  Otherwise evaluation will crash in terminal.

Usage examples:

# Fine-tune + evaluate (will create a new fine-tune job each run)
uv run python experiments/gpt_finetune_eval.py --train_size 200 --val_size 50 --test_size 100 --epochs 1

# Evaluate only (NO fine-tune job created)
uv run python experiments/gpt_finetune_eval.py --reuse_model "ft:..." --test_size 100

# Evaluate only using previously saved model name
uv run python experiments/gpt_finetune_eval.py --reuse_saved_model --test_size 200

Requirements:
- OPENAI_API_KEY in environment or .env
- (optional) HF_TOKEN in environment or .env for HF private access (dataset is public)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from openai import OpenAI

from price_predictor.items import Item
from price_predictor.evaluator import evaluate


# -----------------------------
# Helpers
# -----------------------------

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_jsonl(rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write one JSON object per line."""
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_training_rows(items: list[Item]) -> list[dict[str, Any]]:
    """
    Convert Items into chat fine-tuning examples.

    - User: asks for a price, no explanation
    - Assistant: ground-truth price as "$12.34"
    """
    rows: list[dict[str, Any]] = []
    for it in items:
        user_prompt = (
            "Estimate the price of the item based on the description.\n"
            "Respond with ONLY the price as a number in dollars (you may include a leading $). "
            "No explanation.\n\n"
            f"Description:\n{it.summary}"
        )
        assistant = f"${float(it.price):.2f}"

        rows.append(
            {
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": assistant},
                ]
            }
        )
    return rows


def upload_file(client: OpenAI, path: Path) -> str:
    """Upload JSONL to OpenAI Files API for fine-tuning."""
    with path.open("rb") as f:
        resp = client.files.create(file=f, purpose="fine-tune")
    return resp.id


def wait_for_finetune(client: OpenAI, job_id: str, poll_s: int = 20) -> dict[str, Any]:
    """Poll fine-tune job until it finishes."""
    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        status = job.status
        print(f"[fine-tune] status={status}")
        if status in ("succeeded", "failed", "cancelled"):
            return job.model_dump() if hasattr(job, "model_dump") else dict(job)
        time.sleep(poll_s)


def make_predictor(client: OpenAI, model_name: str) -> Callable[[Item], str]:
    """
    Returns a predictor(Item) -> str function.
    evaluator.py extracts the first number from the returned string.
    """
    def predict(item: Item) -> str:
        prompt = (
            "Estimate the price of the item based on the description.\n"
            "Respond with ONLY the price as a number in dollars (you may include a leading $). "
            "No explanation.\n\n"
            f"Description:\n{item.summary}"
        )

        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
        )
        return (resp.choices[0].message.content or "").strip()

    return predict


def load_splits(dataset_id: str) -> tuple[list[Item], list[Item], list[Item]]:
    """
    Your Item.from_hub() returns (train, validation, test) as a tuple of lists.
    This wrapper is here so everything stays obvious and consistent.
    """
    train, val, test = Item.from_hub(dataset_id)
    return train, val, test


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY (set it in your .env or environment).")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ed-donner/items_lite", help="HF dataset repo id")
    parser.add_argument("--base_model", default="gpt-4o-mini-2024-07-18", help="Base model to fine-tune")
    parser.add_argument("--train_size", type=int, default=1000, help="How many train examples")
    parser.add_argument("--val_size", type=int, default=200, help="How many validation examples")
    parser.add_argument("--test_size", type=int, default=500, help="How many test examples to evaluate")
    parser.add_argument("--epochs", type=int, default=2, help="Fine-tune epochs")
    parser.add_argument("--poll_s", type=int, default=20, help="Polling interval seconds")
    parser.add_argument("--suffix", default="amazon-pricer", help="Fine-tuned model suffix")

    # Key safety feature: reuse an existing fine-tuned model (skip fine-tune job creation)
    parser.add_argument(
        "--reuse_model",
        type=str,
        default=None,
        help="If provided, skip fine-tuning and evaluate using this fine-tuned model id."
    )
    parser.add_argument(
        "--reuse_saved_model",
        action="store_true",
        help="If set, read results/llm/fine_tuned_model.txt and evaluate using that model id."
    )

    # Optional: reduce parallelism on evaluation if you hit rate limits
    parser.add_argument("--workers", type=int, default=5, help="Evaluator workers/threads (API rate limits may apply)")
    parser.add_argument("--eval_size", type=int, default=None, help="Evaluator 'size' arg (overrides test_size if set)")

    args = parser.parse_args()

    client = OpenAI(api_key=api_key)

    # Output directory
    out_dir = ensure_dir("results/llm")
    saved_model_file = out_dir / "fine_tuned_model.txt"

    # Resolve model to use (reuse takes precedence)
    fine_tuned_model: str | None = None

    if args.reuse_model:
        fine_tuned_model = args.reuse_model.strip()
        print(f"Reusing provided fine-tuned model: {fine_tuned_model}")

    elif args.reuse_saved_model:
        if not saved_model_file.exists():
            raise RuntimeError(f"--reuse_saved_model was set but {saved_model_file} does not exist.")
        fine_tuned_model = saved_model_file.read_text(encoding="utf-8").strip()
        print(f"Reusing saved fine-tuned model from file: {fine_tuned_model}")

    # Load dataset splits
    train, val, test = load_splits(args.dataset)

    # Slice splits
    train = train[: args.train_size]
    val = val[: args.val_size]
    test = test[: args.test_size]

    print(f"Loaded: train={len(train)} val={len(val)} test={len(test)}")

    # If we don't have a model yet, we will fine-tune now
    job_id: str | None = None
    training_file_id: str | None = None
    validation_file_id: str | None = None

    if fine_tuned_model is None:
        # 1) Build JSONL
        train_jsonl = out_dir / "train.jsonl"
        val_jsonl = out_dir / "val.jsonl"

        train_rows = build_training_rows(train)
        val_rows = build_training_rows(val)

        write_jsonl(train_rows, train_jsonl)
        write_jsonl(val_rows, val_jsonl)

        # 2) Upload
        training_file_id = upload_file(client, train_jsonl)
        validation_file_id = upload_file(client, val_jsonl)
        print(f"Uploaded files: training={training_file_id}, validation={validation_file_id}")

        # 3) Create fine-tuning job (supervised)
        job = client.fine_tuning.jobs.create(
            training_file=training_file_id,
            validation_file=validation_file_id,
            model=args.base_model,
            suffix=args.suffix,
            method={
                "type": "supervised",
                "supervised": {"hyperparameters": {"n_epochs": args.epochs}},
            },
        )
        job_id = job.id
        print(f"Fine-tune job created: {job_id}")

        # 4) Wait for completion
        final_job = wait_for_finetune(client, job_id, poll_s=args.poll_s)

        if final_job.get("status") != "succeeded":
            raise RuntimeError(f"Fine-tune did not succeed. Final job: {final_job}")

        fine_tuned_model = final_job.get("fine_tuned_model")
        if not fine_tuned_model:
            raise RuntimeError(f"Job succeeded but no fine_tuned_model found. Final job: {final_job}")

        saved_model_file.write_text(fine_tuned_model, encoding="utf-8")
        print(f"Fine-tuned model: {fine_tuned_model}")

    # Evaluate
    predictor = make_predictor(client, fine_tuned_model)

    # evaluator.evaluate() signature in your evaluator.py:
    # evaluate(function, data, size=..., workers=...)
    eval_size = args.eval_size if args.eval_size is not None else len(test)

    results = evaluate(predictor, test, size=eval_size, workers=args.workers)

    # Save summary
    summary = {
        "dataset": args.dataset,
        "base_model": args.base_model,
        "fine_tuned_model": fine_tuned_model,
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "epochs": args.epochs,
        "job_id": job_id,
        "training_file_id": training_file_id,
        "validation_file_id": validation_file_id,
        "workers": args.workers,
        "evaluate_return": results,
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {out_dir / 'run_summary.json'}")


if __name__ == "__main__":
    main()
