"""
Neural Network training + evaluation in ONE file (CLI-friendly).

This script:
1) Loads (train, validation, test) from Item.from_hub()
2) Vectorizes item.summary with HashingVectorizer
3) Trains a deep residual MLP to predict log(price+1) (normalized)
4) Evaluates on test split using your evaluator.evaluate()
5) Saves artifacts to results/nn/

Run:
uv run python experiments/nn_train_eval.py --train_size 10000 --val_size 2000 --test_size 1000 --epochs 5

Evaluate only (no retrain):
uv run python experiments/nn_train_eval.py --reuse_saved --test_size 1000
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from tqdm.auto import tqdm  # ✅ works in terminal & notebooks
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.feature_extraction.text import HashingVectorizer

from price_predictor.items import Item
from price_predictor.evaluator import evaluate


# -----------------------------
# Model
# -----------------------------

class ResidualBlock(nn.Module):
    def __init__(self, hidden_size: int, dropout_prob: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.block(x)
        out = out + residual  # skip connection
        return self.relu(out)


class DeepNeuralNetwork(nn.Module):
    def __init__(self, input_size: int, num_layers: int = 10, hidden_size: int = 4096, dropout_prob: float = 0.2):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
        )

        self.residual_blocks = nn.ModuleList(
            [ResidualBlock(hidden_size, dropout_prob) for _ in range(num_layers - 2)]
        )

        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        for block in self.residual_blocks:
            x = block(x)
        return self.output_layer(x)


# -----------------------------
# Runner
# -----------------------------

class DeepNeuralNetworkRunner:
    def __init__(self, train: list[Item], val: list[Item], n_features: int = 5000):
        self.train_data = train
        self.val_data = val
        self.n_features = n_features

        self.vectorizer: HashingVectorizer | None = None
        self.model: DeepNeuralNetwork | None = None
        self.device: torch.device | None = None

        self.loss_function: nn.Module | None = None
        self.optimizer: optim.Optimizer | None = None
        self.scheduler: Any = None

        self.train_loader: DataLoader | None = None

        # Normalization stats for log(price+1)
        self.y_mean: torch.Tensor | None = None
        self.y_std: torch.Tensor | None = None

        # Cached tensors
        self.X_val: torch.Tensor | None = None
        self.y_val: torch.Tensor | None = None
        self.y_val_norm: torch.Tensor | None = None

        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

    def _pick_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def setup(self, hidden_size: int = 4096, num_layers: int = 10, dropout_prob: float = 0.2):
        # HashingVectorizer does not need fitting; fit_transform is harmless but not required.
        self.vectorizer = HashingVectorizer(
            n_features=self.n_features,
            stop_words="english",
            binary=True
        )

        # --- Train tensors ---
        train_docs = [it.summary for it in self.train_data]
        X_train_sparse = self.vectorizer.transform(train_docs)
        X_train = torch.FloatTensor(X_train_sparse.toarray())

        y_train_np = np.array([float(it.price) for it in self.train_data], dtype=np.float32)
        y_train = torch.FloatTensor(y_train_np).unsqueeze(1)

        # --- Val tensors ---
        val_docs = [it.summary for it in self.val_data]
        X_val_sparse = self.vectorizer.transform(val_docs)
        X_val = torch.FloatTensor(X_val_sparse.toarray())

        y_val_np = np.array([float(it.price) for it in self.val_data], dtype=np.float32)
        y_val = torch.FloatTensor(y_val_np).unsqueeze(1)

        # Predict log(price+1), then normalize
        y_train_log = torch.log(y_train + 1.0)
        y_val_log = torch.log(y_val + 1.0)

        self.y_mean = y_train_log.mean()
        self.y_std = y_train_log.std().clamp_min(1e-6)  # safety

        y_train_norm = (y_train_log - self.y_mean) / self.y_std
        y_val_norm = (y_val_log - self.y_mean) / self.y_std

        # Create model
        self.model = DeepNeuralNetwork(
            input_size=X_train.shape[1],
            num_layers=num_layers,
            hidden_size=hidden_size,
            dropout_prob=dropout_prob
        )

        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Deep Neural Network created with {total_params:,} parameters")

        self.device = self._pick_device()
        print(f"Using device: {self.device}")

        self.model.to(self.device)

        self.loss_function = nn.L1Loss()  # MAE in normalized log space
        self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.01)
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=10, eta_min=0)

        train_ds = TensorDataset(X_train, y_train_norm)
        self.train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

        # cache val tensors for validation step + inference later
        self.X_val = X_val
        self.y_val = y_val
        self.y_val_norm = y_val_norm

    def train(self, epochs: int = 5):
        assert self.model and self.device and self.loss_function and self.optimizer and self.scheduler and self.train_loader
        assert self.X_val is not None and self.y_val is not None and self.y_val_norm is not None
        assert self.y_mean is not None and self.y_std is not None

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_losses = []

            for batch_X, batch_y in tqdm(self.train_loader, desc=f"Epoch {epoch}/{epochs}"):
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.loss_function(outputs, batch_y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_losses.append(loss.item())

            # Validation (prints meaningful MAE in dollars)
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(self.X_val.to(self.device))
                val_loss = self.loss_function(val_outputs, self.y_val_norm.to(self.device))

                # unnormalize + exp back to dollars
                val_outputs_orig = torch.exp(val_outputs * self.y_std + self.y_mean) - 1.0
                mae = torch.abs(val_outputs_orig - self.y_val.to(self.device)).mean()

            print(f"Epoch [{epoch}/{epochs}]")
            print(f"Train Loss: {float(np.mean(train_losses)):.4f}, Val Loss: {val_loss.item():.4f}")
            print(f"Val mean absolute error: ${mae.item():.2f}")
            print(f"Learning rate: {self.scheduler.get_last_lr()[0]:.6f}")

            self.scheduler.step()

    def save(self, out_dir: Path):
        """Save model + vectorizer + normalization stats."""
        assert self.model and self.vectorizer and self.device
        assert self.y_mean is not None and self.y_std is not None

        out_dir.mkdir(parents=True, exist_ok=True)

        torch.save(self.model.state_dict(), out_dir / "model.pt")

        with (out_dir / "vectorizer.pkl").open("wb") as f:
            pickle.dump(self.vectorizer, f)

        stats = {"y_mean": float(self.y_mean.item()), "y_std": float(self.y_std.item()), "n_features": self.n_features}
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    def load(self, out_dir: Path, hidden_size: int = 4096, num_layers: int = 10, dropout_prob: float = 0.2):
        """Load model + vectorizer + stats."""
        stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
        self.n_features = int(stats["n_features"])
        self.y_mean = torch.tensor(stats["y_mean"], dtype=torch.float32)
        self.y_std = torch.tensor(stats["y_std"], dtype=torch.float32)

        with (out_dir / "vectorizer.pkl").open("rb") as f:
            self.vectorizer = pickle.load(f)

        self.device = self._pick_device()

        # Recreate model with same input size
        # HashingVectorizer input size is n_features
        self.model = DeepNeuralNetwork(
            input_size=self.n_features,
            num_layers=num_layers,
            hidden_size=hidden_size,
            dropout_prob=dropout_prob
        )
        self.model.load_state_dict(torch.load(out_dir / "model.pt", map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def inference(self, item: Item) -> float:
        """Predict price in dollars for one Item."""
        assert self.model and self.vectorizer and self.device
        assert self.y_mean is not None and self.y_std is not None

        self.model.eval()
        with torch.no_grad():
            vec = self.vectorizer.transform([item.summary])
            x = torch.FloatTensor(vec.toarray()).to(self.device)
            pred_norm = self.model(x)[0]
            price = torch.exp(pred_norm * self.y_std + self.y_mean) - 1.0
            return float(max(0.0, price.item()))


# -----------------------------
# Main
# -----------------------------

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ed-donner/items_lite")
    parser.add_argument("--train_size", type=int, default=10000)
    parser.add_argument("--val_size", type=int, default=2000)
    parser.add_argument("--test_size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=5)

    parser.add_argument("--reuse_saved", action="store_true", help="Skip training and load results/nn artifacts")

    # Model hyperparams (exposed so you can sweep later)
    parser.add_argument("--n_features", type=int, default=5000)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--num_layers", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.2)

    # Evaluator threading
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--eval_size", type=int, default=None)

    args = parser.parse_args()

    out_dir = ensure_dir("results/nn")

    # Load dataset
    train, val, test = Item.from_hub(args.dataset)
    train = train[: args.train_size]
    val = val[: args.val_size]
    test = test[: args.test_size]
    print(f"Loaded: train={len(train)} val={len(val)} test={len(test)}")

    runner = DeepNeuralNetworkRunner(train, val, n_features=args.n_features)

    if args.reuse_saved:
        runner.load(
            out_dir,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout_prob=args.dropout
        )
        print("Loaded saved NN artifacts from results/nn/")
    else:
        runner.setup(
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout_prob=args.dropout
        )
        runner.train(epochs=args.epochs)
        runner.save(out_dir)
        print("Saved NN artifacts to results/nn/")

    # Predictor wrapper for your evaluator
    def predictor(item: Item) -> float:
        return runner.inference(item)

    eval_size = args.eval_size if args.eval_size is not None else len(test)
    results = evaluate(predictor, test, size=eval_size, workers=args.workers)

    summary = {
        "dataset": args.dataset,
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "epochs": args.epochs,
        "n_features": args.n_features,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "workers": args.workers,
        "evaluate_return": results,
    }
    (Path(out_dir) / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {Path(out_dir) / 'run_summary.json'}")


if __name__ == "__main__":
    main()
