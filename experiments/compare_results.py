import json
from pathlib import Path

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    llm_path = Path("results/llm/run_summary.json")
    nn_path = Path("results/nn/run_summary.json")

    if not llm_path.exists():
        raise FileNotFoundError(f"Missing {llm_path}. Run the GPT eval first.")
    if not nn_path.exists():
        raise FileNotFoundError(f"Missing {nn_path}. Run the NN eval first.")

    llm = load_json(llm_path)
    nn = load_json(nn_path)

    # These are stored as 'evaluate_return' which may be None depending on evaluator.
    # So we rely on you to paste your final metrics into README as the source of truth.
    summary = {
        "dataset": llm.get("dataset") or nn.get("dataset"),
        "llm": {
            "fine_tuned_model": llm.get("fine_tuned_model"),
            "train_size": llm.get("train_size"),
            "val_size": llm.get("val_size"),
            "test_size": llm.get("test_size"),
        },
        "nn": {
            "train_size": nn.get("train_size"),
            "val_size": nn.get("val_size"),
            "test_size": nn.get("test_size"),
            "hidden_size": nn.get("hidden_size"),
            "num_layers": nn.get("num_layers"),
            "n_features": nn.get("n_features"),
        }
    }

    out_dir = Path("results/compare")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "compare_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Wrote:", out_file)
    print("\n(Your metrics table should be in README. This file captures run config.)")

if __name__ == "__main__":
    main()
