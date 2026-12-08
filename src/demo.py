"""Show the primary model on held-out river situations from the test set.

Examples are drawn at random using the seed, so they are not hand-picked to look good. Hole
cards are never loaded here, and the model only receives its approved features.

Usage: python -m src.demo [--n 5] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.feature_engineering import OBSERVABLE_COLUMNS, assert_no_leakage, build_features
from src.load_data import load_split
from src.train_neural_network import BluffNet, predict_probability

ROOT = Path(__file__).resolve().parents[1]
LINE_MEANING = {
    "A": "the bettor bet or raised", "P": "only others bet or raised", "C": "everyone checked",
}


def load_primary_model(folder: Path = ROOT / "models/primary"):
    config = json.loads((folder / "config.json").read_text())
    network = BluffNet(config["n_inputs"], config["hidden_1"], config["hidden_2"])
    network.load_state_dict(torch.load(folder / "network.pt", weights_only=True))
    return network, joblib.load(folder / "preprocessor.joblib"), config


def predicted_class(probability: float, threshold: float) -> str:
    return "Bluff" if probability >= threshold else "Value"


def describe_situation(observable: pd.Series, features: pd.Series) -> list[str]:
    """Describe what an opposing player could see at the moment of the bet."""
    board = f"{observable['flop'][:2]} {observable['flop'][2:4]} {observable['flop'][4:6]} {observable['turn']} {observable['river']}"
    line = features["betting_line"]
    return [
        f"Board:          {board}",
        f"Players:        {int(features['n_active_players'])} still in the hand, {int(features['n_players_dealt'])} dealt in",
        f"Bettor:         {features['position']}, {'last to act' if features['bettor_in_position'] else 'not last to act'}",
        f"Action:         {features['action_type']} of {features['river_bet_bb']:.1f} big blinds"
        + (" (all-in)" if features["is_all_in"] else ""),
        f"Pot before:     {features['pot_before_bb']:.1f} big blinds, so bet-to-pot is {features['bet_to_pot']:.2f}",
        f"Earlier betting: on the flop {LINE_MEANING[line[0]]}; on the turn {LINE_MEANING[line[1]]}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    network, preprocessor, config = load_primary_model()
    features = config["features"]
    assert_no_leakage(features)
    # The frozen test evaluation is complete, so reading held-out rows here cannot affect any choice.
    test = load_split("test", features, allow_test=True)
    actions = pd.read_parquet(ROOT / "data/interim/final_river_actions.parquet", columns=OBSERVABLE_COLUMNS)
    actions = test.action_ids.to_frame().merge(actions, on="action_id", validate="one_to_one")
    described = build_features(actions)
    probabilities = predict_probability(network, preprocessor.transform(test.X))

    threshold = config["threshold"]
    print("Primary model: neural network without board features")
    print(f"Decision threshold, chosen on validation data: {threshold:.2f}")
    print("Labels are proxies based on hand strength, not known player intent.")
    print("The board is shown for context. This model does not use it,")
    print("because board features predict our labels even from random hole cards.")
    picks = np.random.default_rng(args.seed).choice(len(test.y), size=args.n, replace=False)
    correct = 0
    for number, index in enumerate(picks, 1):
        probability = float(probabilities[index])
        label = "Bluff" if test.y.iloc[index] == 1 else "Value"
        predicted = predicted_class(probability, threshold)
        correct += predicted == label
        print(f"\nExample {number}")
        print("\n".join(describe_situation(actions.iloc[index], described.iloc[index])))
        print(f"Proxy label:    {label}")
        print(f"Bluff chance:   {probability:.1%}")
        print(f"Prediction:     {predicted} ({'correct' if predicted == label else 'wrong'})")
    print(f"\n{correct} of {args.n} correct in this random sample. A small sample does not measure performance;")
    print("see results/tables/final_model_comparison.md for test results.")


if __name__ == "__main__":
    main()
