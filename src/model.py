"""CPU-friendly wildfire spread prediction model and baseline evaluator.

Task formulation:
  Predict WHERE an existing active fire (PrevFireMask == 1) will spread to
  newly burning cells (PrevFireMask == 0 AND FireMask == 1) on the next day.
  This is NOT an independent ignition model.

Strict leakage & masking guarantees:
  - `FireMask` (next-day target) is NEVER used as an input feature.
  - Candidate cells are restricted to unburned known cells (`PrevFireMask == 0`)
    within `candidate_radius` pixels of an observed active fire (`PrevFireMask == 1`).
  - Unknown target cells (`FireMask < 0` or non-finite) are MASKED OUT from both
    training and evaluation.
  - Baseline and Logistic Regression are evaluated on the EXACT SAME held-out
    test examples and eligible candidate cells.

Metrics reported for newly burning cells:
  - Precision, Recall, IoU (Jaccard index)
  - Number of evaluated examples, eligible candidate cells, and positive cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import FireSample

KERNEL_8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)
KERNEL_4 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32)

# Raw feature channels pulled from each sample if present (FireMask is strictly excluded)
ENV_FEATURE_ORDER: list[str] = [
    "elevation",
    "th",
    "vs",
    "tmmn",
    "tmmx",
    "sph",
    "pr",
    "pdsi",
    "NDVI",
    "population",
    "erc",
]


@dataclass
class SpreadDatasetArrays:
    """Flattened candidate-cell dataset for training or evaluation."""

    X: np.ndarray  # float32 (N_candidates, N_features)
    y: np.ndarray  # int8 (N_candidates,) 1 = newly burning, 0 = stayed unburned
    adj_baseline: np.ndarray  # int8 (N_candidates,) 1 if 8-neighbor of active fire
    feature_names: list[str]
    n_examples_total: int
    n_examples_used: int
    n_candidates: int
    n_positives: int


@dataclass
class ClassificationMetrics:
    """Binary metrics for newly burning candidate cells."""

    precision: float
    recall: float
    iou: float
    tp: int
    fp: int
    fn: int
    tn: int
    n_examples: int
    n_eligible_cells: int
    n_positive_cells: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "iou": round(self.iou, 4),
            "tp": int(self.tp),
            "fp": int(self.fp),
            "fn": int(self.fn),
            "tn": int(self.tn),
            "n_examples": int(self.n_examples),
            "n_eligible_cells": int(self.n_eligible_cells),
            "n_positive_cells": int(self.n_positive_cells),
        }


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_examples: int,
) -> ClassificationMetrics:
    """Compute precision, recall, and IoU for newly burning cells."""
    yt = y_true.astype(bool)
    yp = y_pred.astype(bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    tn = int(np.sum((~yt) & (~yp)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return ClassificationMetrics(
        precision=float(precision),
        recall=float(recall),
        iou=float(iou),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        n_examples=int(n_examples),
        n_eligible_cells=int(yt.size),
        n_positive_cells=int(np.sum(yt)),
    )


def _compute_sample_feature_maps(
    sample: FireSample,
    env_features: list[str],
    candidate_radius: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build per-pixel feature tensor (H, W, F), candidate mask, and 8-neighbor mask.

    Never reads `sample.target_mask`!
    """
    prev = sample.prev_fire_mask
    # Safety check: ignore unknown prev values (-1) when detecting active fire
    active = prev == 1.0
    if not np.any(active):
        empty_mask = np.zeros(prev.shape, dtype=bool)
        return np.zeros((*prev.shape, 0), dtype=np.float32), empty_mask, empty_mask, []

    active_f = active.astype(np.float32)
    dist_to_front = distance_transform_edt(~active).astype(np.float32)
    nb8 = convolve(active_f, KERNEL_8, mode="constant", cval=0.0)
    nb4 = convolve(active_f, KERNEL_4, mode="constant", cval=0.0)
    is_adj_8 = nb8 >= 1.0

    # Candidate cells: currently unburned (PrevFireMask == 0) and within radius of active front
    cand_mask = (prev == 0.0) & (dist_to_front <= candidate_radius) & (dist_to_front > 0.0)

    feat_arrays: list[np.ndarray] = [
        dist_to_front,
        nb8,
        nb4,
        (dist_to_front <= 1.5).astype(np.float32),
    ]
    feat_names: list[str] = [
        "dist_to_front_cells",
        "neighbor_fire_count_8",
        "neighbor_fire_count_4",
        "is_adjacent_8",
    ]

    # Gradient of distance field points outward from active fire toward candidate cell
    grad_r, grad_c = np.gradient(dist_to_front)
    grad_norm = np.hypot(grad_r, grad_c) + 1e-6
    out_r = grad_r / grad_norm
    out_c = grad_c / grad_norm

    if "th" in sample.features and "vs" in sample.features:
        th_deg = np.nan_to_num(sample.features["th"], nan=0.0)
        vs = np.nan_to_num(sample.features["vs"], nan=0.0)
        rad = np.deg2rad(th_deg)
        w_dr = -np.cos(rad)
        w_dc = np.sin(rad)
        upwind_align = (out_r * w_dr + out_c * w_dc).astype(np.float32)
        wind_push = (upwind_align * vs).astype(np.float32)
        feat_arrays.extend([upwind_align, wind_push])
        feat_names.extend(["wind_alignment_cos", "wind_push_ms"])

    if "elevation" in sample.features:
        elev = np.nan_to_num(sample.features["elevation"], nan=0.0)
        dz_dr, dz_dc = np.gradient(elev)
        slope_mag = np.hypot(dz_dr, dz_dc).astype(np.float32)
        uphill_from_fire = (out_r * dz_dr + out_c * dz_dc).astype(np.float32)
        feat_arrays.extend([slope_mag, uphill_from_fire])
        feat_names.extend(["elev_grad_mag", "uphill_along_spread"])

    for name in env_features:
        if name == "FireMask":
            raise RuntimeError("Leakage guard triggered: FireMask must never be used as input.")
        arr = sample.features.get(name)
        if arr is None:
            continue
        clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        feat_arrays.append(clean)
        feat_names.append(name)

    stack = np.stack(feat_arrays, axis=-1)
    return stack, cand_mask, is_adj_8, feat_names


def select_common_env_features(samples: list[FireSample]) -> list[str]:
    """Return ordered list of environmental input features present in ALL samples."""
    if not samples:
        return []
    common = set(samples[0].features.keys())
    for s in samples[1:]:
        common &= set(s.features.keys())
    common.discard("FireMask")
    common.discard("PrevFireMask")
    return [f for f in ENV_FEATURE_ORDER if f in common]


def build_candidate_dataset(
    samples: list[FireSample],
    env_features: list[str],
    candidate_radius: float = 3.0,
) -> SpreadDatasetArrays:
    """Extract masked candidate-cell features and labels from a list of samples."""
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    adj_parts: list[np.ndarray] = []
    feature_names: list[str] = []
    n_used = 0

    for sample in samples:
        stack, cand_mask, is_adj_8, names = _compute_sample_feature_maps(
            sample, env_features=env_features, candidate_radius=candidate_radius
        )
        if not np.any(cand_mask):
            continue

        # Mask out unknown next-day target cells (FireMask == -1 or non-finite)
        tgt = sample.target_mask
        known_tgt = np.isfinite(tgt) & ((tgt == 0.0) | (tgt == 1.0))
        eligible = cand_mask & known_tgt
        if not np.any(eligible):
            continue

        if not feature_names:
            feature_names = names

        X_parts.append(stack[eligible])
        y_parts.append((tgt[eligible] == 1.0).astype(np.int8))
        adj_parts.append(is_adj_8[eligible].astype(np.int8))
        n_used += 1

    if not X_parts:
        return SpreadDatasetArrays(
            X=np.zeros((0, len(feature_names)), dtype=np.float32),
            y=np.zeros((0,), dtype=np.int8),
            adj_baseline=np.zeros((0,), dtype=np.int8),
            feature_names=feature_names,
            n_examples_total=len(samples),
            n_examples_used=0,
            n_candidates=0,
            n_positives=0,
        )

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    adj = np.concatenate(adj_parts, axis=0)

    return SpreadDatasetArrays(
        X=X,
        y=y,
        adj_baseline=adj,
        feature_names=feature_names,
        n_examples_total=len(samples),
        n_examples_used=n_used,
        n_candidates=int(y.size),
        n_positives=int(np.sum(y == 1)),
    )


def train_logistic_spread_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> Pipeline:
    """Fit a small, CPU-friendly standardized Logistic Regression pipeline."""
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def tune_threshold_for_iou(y_val: np.ndarray, probs_val: np.ndarray) -> float:
    """Choose the probability threshold maximizing validation IoU."""
    if y_val.size == 0 or np.sum(y_val == 1) == 0:
        return 0.5
    best_thr = 0.5
    best_iou = -1.0
    for thr in np.linspace(0.20, 0.85, 27):
        preds = (probs_val >= thr).astype(np.int8)
        m = compute_binary_metrics(y_val, preds, n_examples=1)
        if m.iou > best_iou:
            best_iou = m.iou
            best_thr = float(thr)
    return round(best_thr, 4)


def predict_sample_risk_map(
    model: Pipeline,
    sample: FireSample,
    env_features: list[str],
    candidate_radius: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict spread probability map (H, W) and candidate mask (H, W) for one sample."""
    stack, cand_mask, _, _ = _compute_sample_feature_maps(
        sample, env_features=env_features, candidate_radius=candidate_radius
    )
    risk = np.zeros(sample.prev_fire_mask.shape, dtype=np.float32)
    if np.any(cand_mask):
        probs = model.predict_proba(stack[cand_mask])[:, 1].astype(np.float32)
        risk[cand_mask] = probs
    return risk, cand_mask
