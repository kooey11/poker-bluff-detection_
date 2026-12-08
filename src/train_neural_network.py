"""Small feed-forward network in PyTorch, with early stopping on validation loss.

Architecture: input -> hidden -> ReLU -> hidden -> ReLU -> 1 output logit.
There is no sigmoid layer, because BCEWithLogitsLoss applies one internally. A sigmoid is
applied only when converting logits to probabilities for evaluation.

Selection rule, fixed before results were seen: highest validation PR-AUC. Validation data
is used for early stopping and selection, so its score is slightly optimistic. The untouched
test set in Phase 5 gives the fair estimate.

Usage: python -m src.train_neural_network
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import bootstrap_interval, compute_metrics
from src.feature_engineering import ALL_FEATURES, build_preprocessor
from src.load_data import load_split

ROOT = Path(__file__).resolve().parents[1]
FINAL_SEEDS = 5


@dataclass(frozen=True)
class NetConfig:
    hidden_1: int = 64
    hidden_2: int = 32
    learning_rate: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 8


SEARCH = [
    NetConfig(64, 32, 1e-3), NetConfig(64, 32, 3e-4),
    NetConfig(32, 16, 1e-3), NetConfig(32, 16, 3e-4),
    NetConfig(128, 64, 1e-3), NetConfig(128, 64, 3e-4),
]


class BluffNet(nn.Module):
    def __init__(self, n_inputs: int, hidden_1: int = 64, hidden_2: int = 32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, hidden_1), nn.ReLU(),
            nn.Linear(hidden_1, hidden_2), nn.ReLU(),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs).squeeze(-1)


def to_tensor(array) -> torch.Tensor:
    if hasattr(array, "toarray"):
        array = array.toarray()
    return torch.tensor(np.array(array, dtype=np.float32))


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_network(X_train, y_train, X_valid, y_valid, config: NetConfig, seed: int) -> tuple[BluffNet, list[dict]]:
    """Train with early stopping and return the weights from the best validation epoch."""
    set_seed(seed)
    X_train, X_valid = to_tensor(X_train), to_tensor(X_valid)
    y_train = torch.tensor(np.array(y_train), dtype=torch.float32)
    y_valid = torch.tensor(np.array(y_valid), dtype=torch.float32)
    model = BluffNet(X_train.shape[1], config.hidden_1, config.hidden_2)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=config.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_loss, best_state, best_epoch = float("inf"), None, 0
    history: list[dict] = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = loss_function(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(targets)
        model.eval()
        with torch.no_grad():
            valid_loss = loss_function(model(X_valid), y_valid).item()
        history.append({"epoch": epoch, "train_loss": total / len(y_train), "valid_loss": valid_loss})
        if valid_loss < best_loss:
            best_loss, best_state, best_epoch = valid_loss, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= config.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_probability(model: BluffNet, X) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(to_tensor(X))).numpy()


def main() -> None:
    seed = yaml.safe_load((ROOT / "config.yaml").read_text())["seed"]
    tables = ROOT / "results/tables"
    torch.set_num_threads(4)
    train, valid = load_split("train"), load_split("validation")
    # Preprocessing is fitted on training data only.
    preprocessor = build_preprocessor(ALL_FEATURES).fit(train.X)
    X_train, X_valid = preprocessor.transform(train.X), preprocessor.transform(valid.X)

    rows = []
    for config in SEARCH:
        model, history = train_network(X_train, train.y, X_valid, valid.y, config, seed)
        metrics = compute_metrics(valid.y, predict_probability(model, X_valid))
        rows.append({**asdict(config), "epochs_run": len(history),
                     "best_epoch": int(np.argmin([h["valid_loss"] for h in history]) + 1), **metrics})
    search = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    search.round(4).to_csv(tables / "neural_network_search.csv", index=False)
    print("SEARCH\n", search.round(4)[["hidden_1", "hidden_2", "learning_rate", "epochs_run", "best_epoch", "pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1"]].to_string(index=False))
    best = search.iloc[0]
    config = NetConfig(int(best["hidden_1"]), int(best["hidden_2"]), float(best["learning_rate"]))

    # Random starting weights can change results, so show the spread across seeds.
    seed_rows, runs = [], []
    for offset in range(FINAL_SEEDS):
        model, history = train_network(X_train, train.y, X_valid, valid.y, config, seed + offset)
        metrics = compute_metrics(valid.y, predict_probability(model, X_valid))
        seed_rows.append({"seed": seed + offset, "epochs_run": len(history), "pr_auc": metrics["pr_auc"], "roc_auc": metrics["roc_auc"]})
        runs.append((model, history))
    seeds = pd.DataFrame(seed_rows)
    seeds.round(4).to_csv(tables / "neural_network_seeds.csv", index=False)
    print("\nACROSS SEEDS\n", seeds.round(4).to_string(index=False))

    # The saved model uses the project seed, not the best of five, to avoid picking a lucky run.
    model, history = runs[0]
    scores = predict_probability(model, X_valid)
    low, high = bootstrap_interval(valid.y, scores, valid.groups, seed=seed)
    print(f"\nCHOSEN {config}; ROC-AUC {roc_auc_score(valid.y, scores):.3f} (95% CI {low:.3f}-{high:.3f})")
    torch.save(model.state_dict(), ROOT / "models/neural_network.pt")
    joblib.dump(preprocessor, ROOT / "models/neural_network_preprocessor.joblib")
    (ROOT / "models/neural_network_config.json").write_text(json.dumps({**asdict(config), "n_inputs": X_train.shape[1], "seed": seed}, indent=2))
    pd.DataFrame(history).round(5).to_csv(tables / "neural_network_history.csv", index=False)
    pd.DataFrame({"action_id": valid.action_ids, "y": valid.y, "probability": scores}).to_parquet(
        ROOT / "results/predictions/neural_network_validation.parquet", index=False
    )

    # Do seen bettors score higher? Same check as the other models.
    hand_train = load_split("train", split_column="split_hand_only")
    hand_valid = load_split("validation", split_column="split_hand_only")
    hand_preprocessor = build_preprocessor(ALL_FEATURES).fit(hand_train.X)
    hand_X_train, hand_X_valid = hand_preprocessor.transform(hand_train.X), hand_preprocessor.transform(hand_valid.X)
    hand_model, _ = train_network(hand_X_train, hand_train.y, hand_X_valid, hand_valid.y, config, seed)
    hand_scores = predict_probability(hand_model, hand_X_valid)
    seen = hand_valid.groups.isin(hand_train.groups).to_numpy()
    rows = []
    for name, y_true, values, bettors in [
        ("player-disjoint split: all validation", valid.y, scores, valid.groups),
        ("hand-only split: all validation", hand_valid.y, hand_scores, hand_valid.groups),
        ("hand-only split: bettors seen in training", hand_valid.y[seen], hand_scores[seen], hand_valid.groups[seen]),
        ("hand-only split: bettors unseen in training", hand_valid.y[~seen], hand_scores[~seen], hand_valid.groups[~seen]),
    ]:
        low, high = bootstrap_interval(y_true, values, bettors, seed=seed)
        rows.append({"evaluation": name, "n": len(y_true), "roc_auc": roc_auc_score(y_true, values), "roc_auc_low": low, "roc_auc_high": high})
    comparison = pd.DataFrame(rows)
    comparison.round(4).to_csv(tables / "split_comparison_neural_network.csv", index=False)
    print("\nSPLIT COMPARISON\n", comparison.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
