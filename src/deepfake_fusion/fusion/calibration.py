"""Score calibration, fixed-FPR thresholding, and coverage-matched deferral bands."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities in (0, 1) to log-odds logits."""
    p = _clip_prob(probs)
    return np.log(p / (1.0 - p))


def logits_to_probs(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid transform."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class _Linear1DState:
    """Lightweight attribute holder matching LogisticRegression array attributes."""

    def __init__(self) -> None:
        self.coef_ = np.array([[1.0]], dtype=np.float64)
        self.intercept_ = np.array([0.0], dtype=np.float64)
        self.classes_ = np.array([0, 1], dtype=int)


class PlattCalibrator:
    """1D logistic/temperature calibrator fit strictly on development scores."""

    def __init__(self) -> None:
        self.model: Any = _Linear1DState()
        self._is_fit = False

    def fit(self, raw_scores: np.ndarray, labels: np.ndarray, from_logits: bool = False) -> "PlattCalibrator":
        from sklearn.linear_model import LogisticRegression

        x = np.asarray(raw_scores, dtype=np.float64)
        if not from_logits:
            x = probs_to_logits(x)
        lr = LogisticRegression(C=10.0, max_iter=1000)
        lr.fit(x.reshape(-1, 1), np.asarray(labels, dtype=int))
        self.model = lr
        self._is_fit = True
        return self

    def transform(self, raw_scores: np.ndarray, from_logits: bool = False) -> np.ndarray:
        if not self._is_fit:
            return np.asarray(raw_scores, dtype=np.float64)
        x = np.asarray(raw_scores, dtype=np.float64)
        if not from_logits:
            x = probs_to_logits(x)
        coef = float(np.asarray(self.model.coef_, dtype=np.float64).ravel()[0])
        intercept = float(np.asarray(self.model.intercept_, dtype=np.float64).ravel()[0])
        probs = logits_to_probs(x * coef + intercept)
        classes = np.asarray(getattr(self.model, "classes_", [0, 1]), dtype=int)
        if len(classes) == 2 and classes[0] == 1:
            return 1.0 - probs
        return probs

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_fit": self._is_fit,
            "coef": self.model.coef_.tolist() if self._is_fit else [[1.0]],
            "intercept": self.model.intercept_.tolist() if self._is_fit else [0.0],
            "classes": self.model.classes_.tolist() if self._is_fit else [0, 1],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PlattCalibrator":
        cal = cls()
        if payload.get("is_fit", True):
            cal.model.coef_ = np.asarray(payload["coef"], dtype=np.float64)
            cal.model.intercept_ = np.asarray(payload["intercept"], dtype=np.float64)
            cal.model.classes_ = np.asarray(payload.get("classes", [0, 1]), dtype=int)
            cal._is_fit = True
        return cal


def find_threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float = 0.05) -> float:
    """Select the lowest threshold achieving FPR <= target_fpr on development negative samples."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=int)
    neg_scores = np.sort(scores_arr[labels_arr == 0])
    if neg_scores.size == 0:
        return 0.5
    # Quantile so at most target_fpr fraction of negatives >= threshold
    q = float(np.clip(1.0 - target_fpr, 0.0, 1.0))
    thresh = float(np.quantile(neg_scores, q, method="higher" if hasattr(np, "quantile") else "linear"))
    return float(np.clip(thresh + 1e-7, 0.0, 1.0))


def find_clear_threshold_at_fnr(scores: np.ndarray, labels: np.ndarray, target_fnr: float = 0.05) -> float:
    """Select highest auto-clear threshold keeping false-clear FNR <= target_fnr on dev positives."""
    scores_arr = np.asarray(scores, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=int)
    pos_scores = np.sort(scores_arr[labels_arr == 1])
    if pos_scores.size == 0:
        return 0.35
    q = float(np.clip(target_fnr, 0.0, 1.0))
    thresh = float(np.quantile(pos_scores, q, method="lower" if hasattr(np, "quantile") else "linear"))
    return float(np.clip(thresh - 1e-7, 0.0, 1.0))


@dataclass(frozen=True)
class DeferralBand:
    """Thresholds defining automatic flag, automatic clear, and needs_review band."""

    tau_pos: float
    tau_neg: float
    target_coverage: float
    uncertainty_cutoff: float


def compute_uncertainty_score(
    fused_probs: np.ndarray,
    decision_threshold: float,
    audio_quality: np.ndarray | None = None,
    video_quality: np.ndarray | None = None,
    usable_audio: np.ndarray | None = None,
    usable_video: np.ndarray | None = None,
) -> np.ndarray:
    """Higher uncertainty means closer to boundary or degraded/missing stream evidence."""
    probs = np.asarray(fused_probs, dtype=np.float64)
    margin = np.abs(probs - decision_threshold)
    boundary_uncertainty = 1.0 - np.clip(margin * 2.0, 0.0, 1.0)

    if audio_quality is None or video_quality is None:
        return boundary_uncertainty

    qa = np.asarray(audio_quality, dtype=np.float64)
    qv = np.asarray(video_quality, dtype=np.float64)
    if usable_audio is not None:
        qa = np.where(np.asarray(usable_audio, dtype=bool), qa, 0.0)
    if usable_video is not None:
        qv = np.where(np.asarray(usable_video, dtype=bool), qv, 0.0)

    # Low minimum stream quality increases uncertainty especially when fused probability is not strongly positive
    min_q = np.minimum(qa, qv)
    quality_penalty = (1.0 - min_q) * (1.0 - np.clip(probs, 0.0, 1.0))
    return np.clip(0.65 * boundary_uncertainty + 0.35 * quality_penalty, 0.0, 1.0)


def fit_deferral_cutoff_for_coverage(
    uncertainty_scores: np.ndarray,
    target_coverage: float,
) -> float:
    """Find uncertainty cutoff so `target_coverage` fraction of dev samples receive auto decisions."""
    if target_coverage >= 1.0:
        return 1.01
    if target_coverage <= 0.0:
        return -0.01
    return float(np.quantile(np.asarray(uncertainty_scores, dtype=np.float64), target_coverage))


@dataclass
class StandaloneBranchState:
    """Frozen calibration and operating-point state for standalone image or speech inference."""

    modality: str
    selected_model: str
    tau_pos: float
    tau_neg: float
    calibrator: PlattCalibrator
    benchmark_scope: str
    eval_exposure_audit: str
    checkpoint_path: str
    provenance_path: str | None = None
    min_quality_for_clear: float = 0.0
    extra: dict[str, Any] | None = None

    def calibrate_score(self, raw_prob: float) -> float:
        return float(self.calibrator.transform(np.array([raw_prob], dtype=np.float64))[0])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "modality": self.modality,
            "selected_model": self.selected_model,
            "tau_pos": float(self.tau_pos),
            "tau_neg": float(self.tau_neg),
            "calibrator": self.calibrator.to_dict(),
            "benchmark_scope": self.benchmark_scope,
            "eval_exposure_audit": self.eval_exposure_audit,
            "checkpoint_path": self.checkpoint_path,
            "provenance_path": self.provenance_path,
            "min_quality_for_clear": float(self.min_quality_for_clear),
            "extra": self.extra or {},
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "StandaloneBranchState":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            modality=str(payload["modality"]),
            selected_model=str(payload["selected_model"]),
            tau_pos=float(payload["tau_pos"]),
            tau_neg=float(payload["tau_neg"]),
            calibrator=PlattCalibrator.from_dict(payload["calibrator"]),
            benchmark_scope=str(payload["benchmark_scope"]),
            eval_exposure_audit=str(payload.get("eval_exposure_audit", "")),
            checkpoint_path=str(payload["checkpoint_path"]),
            provenance_path=payload.get("provenance_path"),
            min_quality_for_clear=float(payload.get("min_quality_for_clear", 0.0)),
            extra=payload.get("extra"),
        )
