"""Train and evaluate the Kaggle Next Day Wildfire Spread logistic model.

Usage:
  python -m src.train --data-dir data/raw --max-train 200 --max-val 60 --max-test 100

When `data/raw/` is missing, prints exact manual download and extraction steps,
writes `artifacts/kaggle_metrics.json` with `"status": "Not trained"` (NO mock
scores, NO fabricated data), and exits cleanly with code 0.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from .data_loader import (
    DEFAULT_RAW_DIR,
    KAGGLE_URL,
    MANUAL_DOWNLOAD_STEPS,
    get_loader,
)
from .model import (
    build_candidate_dataset,
    compute_binary_metrics,
    predict_sample_risk_map,
    select_common_env_features,
    train_logistic_spread_model,
    tune_threshold_for_iou,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_PATH = ARTIFACTS_DIR / "kaggle_metrics.json"
MODEL_PATH = ARTIFACTS_DIR / "kaggle_model.joblib"
EXAMPLE_PATH = ARTIFACTS_DIR / "kaggle_example.npz"


def save_not_trained_status(data_dir: Path, reason: str, inspection: dict[str, object]) -> None:
    """Persist an honest 'Not trained' status artifact with zero mock scores."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "Not trained",
        "trained": False,
        "reason": reason,
        "dataset_url": KAGGLE_URL,
        "dataset_disclaimer": (
            "Public substitute dataset (U.S., ~1 km resolution, daily intervals). "
            "NOT confirmed as satisfying the organizers' mandatory core-data requirement. "
            "Does NOT validate 100 m or 10-minute simulator forecasts."
        ),
        "inspection": inspection,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_training(
    source: str = "kaggle",
    data_dir: Path = DEFAULT_RAW_DIR,
    max_train: int = 200,
    max_val: int = 60,
    max_test: int = 100,
    candidate_radius: float = 3.0,
    seed: int = 42,
) -> dict[str, object]:
    """Run dataset inspection, training, and held-out evaluation; return metrics dict."""
    loader = get_loader(source=source, data_dir=data_dir)
    inspection = loader.inspect()
    print("=== DATASET INSPECTION ===")
    print(json.dumps(inspection.to_dict(), indent=2))

    if not inspection.found:
        print()
        print(MANUAL_DOWNLOAD_STEPS)
        save_not_trained_status(
            data_dir=data_dir,
            reason=f"Dataset files not found in {data_dir}.",
            inspection=inspection.to_dict(),
        )
        print(f"\nSaved honest status to {METRICS_PATH} ('Not trained').")
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    splits = loader.load_splits(
        max_train=max_train,
        max_val=max_val,
        max_test=max_test,
        seed=seed,
    )
    train_samples = splits["train"]
    val_samples = splits["val"]
    test_samples = splits["test"]

    env_features = select_common_env_features(train_samples + val_samples + test_samples)
    print(f"\nUsing common environmental features ({len(env_features)}): {env_features}")

    train_ds = build_candidate_dataset(train_samples, env_features, candidate_radius=candidate_radius)
    val_ds = build_candidate_dataset(val_samples, env_features, candidate_radius=candidate_radius)
    test_ds = build_candidate_dataset(test_samples, env_features, candidate_radius=candidate_radius)

    if train_ds.n_positives == 0 or train_ds.n_candidates == 0 or test_ds.n_candidates == 0:
        save_not_trained_status(
            data_dir=data_dir,
            reason="Insufficient active-fire / newly-burning candidate cells in loaded subset.",
            inspection=inspection.to_dict(),
        )
        print("Insufficient positive candidate cells to train. Saved 'Not trained'.")
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    print(
        f"Train: {train_ds.n_examples_used}/{train_ds.n_examples_total} examples, "
        f"{train_ds.n_candidates} candidate cells, {train_ds.n_positives} positive"
    )
    print(
        f"Val:   {val_ds.n_examples_used}/{val_ds.n_examples_total} examples, "
        f"{val_ds.n_candidates} candidate cells, {val_ds.n_positives} positive"
    )
    print(
        f"Test:  {test_ds.n_examples_used}/{test_ds.n_examples_total} examples, "
        f"{test_ds.n_candidates} candidate cells, {test_ds.n_positives} positive"
    )

    model = train_logistic_spread_model(train_ds.X, train_ds.y, seed=seed)

    # Tune probability threshold strictly on validation split
    val_probs = model.predict_proba(val_ds.X)[:, 1] if val_ds.n_candidates > 0 else np.array([])
    best_thr = tune_threshold_for_iou(val_ds.y, val_probs)

    # Evaluate Baseline and Logistic Regression on EXACT SAME held-out test cells
    test_probs = model.predict_proba(test_ds.X)[:, 1]
    test_preds = (test_probs >= best_thr).astype(np.int8)

    baseline_metrics = compute_binary_metrics(test_ds.y, test_ds.adj_baseline, n_examples=test_ds.n_examples_used)
    model_metrics = compute_binary_metrics(test_ds.y, test_preds, n_examples=test_ds.n_examples_used)

    # Save model, metrics, and one real held-out example with newly burning cells
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model,
            "env_features": env_features,
            "feature_names": train_ds.feature_names,
            "threshold": best_thr,
            "candidate_radius": candidate_radius,
        },
        MODEL_PATH,
    )

    # Pick a held-out test example that actually has active fire and newly burning cells
    chosen_sample = test_samples[0]
    best_new_count = -1
    for s in test_samples:
        new_burn = int(np.sum((s.prev_fire_mask == 0.0) & (s.target_mask == 1.0)))
        if new_burn > best_new_count:
            best_new_count = new_burn
            chosen_sample = s

    risk_map, cand_mask = predict_sample_risk_map(
        model, chosen_sample, env_features=env_features, candidate_radius=candidate_radius
    )
    np.savez_compressed(
        EXAMPLE_PATH,
        sample_id=np.array(chosen_sample.sample_id),
        prev_fire_mask=chosen_sample.prev_fire_mask.astype(np.float32),
        target_mask=chosen_sample.target_mask.astype(np.float32),
        predicted_risk=risk_map.astype(np.float32),
        candidate_mask=cand_mask.astype(np.uint8),
        threshold=np.array(best_thr, dtype=np.float32),
    )

    metrics_payload = {
        "status": "trained",
        "trained": True,
        "source": source,
        "dataset_url": KAGGLE_URL,
        "dataset_disclaimer": (
            "Public substitute dataset (U.S., ~1 km resolution, daily intervals). "
            "NOT confirmed as satisfying the organizers' mandatory core-data requirement. "
            "Do NOT upsample and claim validation of 100 m or 10-minute simulator forecasts."
        ),
        "subset_caps": {
            "max_train": max_train,
            "max_val": max_val,
            "max_test": max_test,
            "seed": seed,
            "candidate_radius_cells": candidate_radius,
        },
        "splits_used": {
            "train_examples_total": train_ds.n_examples_total,
            "train_examples_with_candidates": train_ds.n_examples_used,
            "train_candidate_cells": train_ds.n_candidates,
            "train_positive_cells": train_ds.n_positives,
            "val_examples_total": val_ds.n_examples_total,
            "val_examples_with_candidates": val_ds.n_examples_used,
            "val_candidate_cells": val_ds.n_candidates,
            "val_positive_cells": val_ds.n_positives,
            "test_examples_total": test_ds.n_examples_total,
            "test_examples_with_candidates": test_ds.n_examples_used,
            "test_candidate_cells": test_ds.n_candidates,
            "test_positive_cells": test_ds.n_positives,
        },
        "env_features": env_features,
        "model_features": train_ds.feature_names,
        "model_type": "LogisticRegression (StandardScaler, class_weight='balanced')",
        "decision_threshold": best_thr,
        "baseline_name": "8-Neighbor Adjacent Spread Baseline",
        "baseline_metrics": baseline_metrics.to_dict(),
        "model_metrics": model_metrics.to_dict(),
        "held_out_example_id": chosen_sample.sample_id,
        "held_out_example_new_fire_cells": int(max(0, best_new_count)),
        "inspection": inspection.to_dict(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved real held-out example to {EXAMPLE_PATH}")
    print("\n=== HELD-OUT TEST EVALUATION (same examples & eligible cells) ===")
    print("Baseline:", json.dumps(baseline_metrics.to_dict(), indent=2))
    print("Model:   ", json.dumps(model_metrics.to_dict(), indent=2))
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CPU-friendly wildfire spread model on Kaggle data.")
    parser.add_argument("--source", default="kaggle", choices=["kaggle", "organizer"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--max-train", type=int, default=200)
    parser.add_argument("--max-val", type=int, default=60)
    parser.add_argument("--max-test", type=int, default=100)
    parser.add_argument("--candidate-radius", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training(
        source=args.source,
        data_dir=args.data_dir,
        max_train=args.max_train,
        max_val=args.max_val,
        max_test=args.max_test,
        candidate_radius=args.candidate_radius,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
