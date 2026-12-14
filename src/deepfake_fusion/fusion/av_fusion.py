"""Audio-visual fusion comparators and three-way missing/degraded-stream decision policy."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from deepfake_fusion.fusion.calibration import (
    PlattCalibrator,
    compute_uncertainty_score,
    find_clear_threshold_at_fnr,
    find_threshold_at_fpr,
    logits_to_probs,
    probs_to_logits,
)


class _AffineScaler:
    """Pure-NumPy StandardScaler-compatible state for zero-dependency inference."""

    def __init__(self) -> None:
        self.mean_ = np.zeros(1, dtype=np.float64)
        self.scale_ = np.ones(1, dtype=np.float64)
        self.var_ = np.ones(1, dtype=np.float64)
        self.n_features_in_ = 1

    def transform(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        safe_scale = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return (arr - self.mean_) / safe_scale


class _LinearHead:
    """Pure-NumPy LogisticRegression-compatible linear binary classifier."""

    def __init__(self) -> None:
        self.coef_ = np.zeros((1, 1), dtype=np.float64)
        self.intercept_ = np.zeros(1, dtype=np.float64)
        self.classes_ = np.array([0, 1], dtype=int)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        logits = arr @ self.coef_.T + self.intercept_
        p1 = logits_to_probs(logits.ravel())
        if len(self.classes_) == 2 and self.classes_[0] == 1:
            p1 = 1.0 - p1
        return np.column_stack([1.0 - p1, p1])

DecisionOutcome = Literal[
    "suspected_manipulation",
    "no_manipulation_detected",
    "needs_review",
]


@dataclass(frozen=True)
class ClipDecision:
    """Structured multimodal decision with quality and deferral diagnostics."""

    outcome: DecisionOutcome
    fused_score: float
    uncertainty: float
    analyzed_streams: str
    audio_score: float | None
    visual_score: float | None
    audio_quality: float
    video_quality: float
    usable_audio: bool
    usable_video: bool
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_no_quality_features(p_a: np.ndarray, p_v: np.ndarray) -> np.ndarray:
    """Feature matrix for learned fusion without quality inputs."""
    pa = np.asarray(p_a, dtype=np.float64)
    pv = np.asarray(p_v, dtype=np.float64)
    la = probs_to_logits(pa)
    lv = probs_to_logits(pv)
    return np.column_stack([pa, pv, la, lv, np.maximum(pa, pv), np.abs(pa - pv)])


def build_quality_aware_features(
    p_a: np.ndarray,
    p_v: np.ndarray,
    q_a: np.ndarray,
    q_v: np.ndarray,
) -> np.ndarray:
    """Feature matrix for quality-aware fusion conditioning on stream reliability."""
    pa = np.asarray(p_a, dtype=np.float64)
    pv = np.asarray(p_v, dtype=np.float64)
    qa = np.clip(np.asarray(q_a, dtype=np.float64), 0.0, 1.0)
    qv = np.clip(np.asarray(q_v, dtype=np.float64), 0.0, 1.0)
    la = probs_to_logits(pa)
    lv = probs_to_logits(pv)

    # Reliability-weighted fusion cues: trust the higher-quality stream when the other is degraded,
    # while preserving strong single-stream positive cues when quality is adequate.
    q_sum = np.maximum(qa + qv, 1e-4)
    w_a = qa / q_sum
    w_v = qv / q_sum
    weighted_prob = w_a * pa + w_v * pv
    weighted_logit = w_a * la + w_v * lv
    reliable_max = np.maximum(pa * np.sqrt(qa), pv * np.sqrt(qv))

    return np.column_stack(
        [
            pa,
            pv,
            la,
            lv,
            qa,
            qv,
            pa * qa,
            pv * qv,
            (1.0 - qa) * pv,
            (1.0 - qv) * pa,
            weighted_prob,
            weighted_logit,
            reliable_max,
            np.minimum(qa, qv),
        ]
    )


def build_bounded_reliability_features(
    p_a: np.ndarray,
    p_v: np.ndarray,
    q_a: np.ndarray,
    q_v: np.ndarray,
    usable_a: np.ndarray | None = None,
    usable_v: np.ndarray | None = None,
) -> np.ndarray:
    """Bounded reliability features that attenuate toward zero as quality drops (never adding fake evidence)."""
    pa = np.asarray(p_a, dtype=np.float64)
    pv = np.asarray(p_v, dtype=np.float64)
    ra = np.clip(np.asarray(q_a, dtype=np.float64), 0.0, 1.0)
    rv = np.clip(np.asarray(q_v, dtype=np.float64), 0.0, 1.0)
    if usable_a is not None:
        ra = np.where(np.asarray(usable_a, dtype=bool), ra, 0.0)
    if usable_v is not None:
        rv = np.where(np.asarray(usable_v, dtype=bool), rv, 0.0)

    ea = np.clip(probs_to_logits(pa) / 5.0, -1.0, 1.0)
    ev = np.clip(probs_to_logits(pv) / 5.0, -1.0, 1.0)

    r_sum = ra + rv
    r_max = np.maximum(ra, rv)
    weighted_ev = np.where(r_sum > 1e-4, r_max * ((ra * ea + rv * ev) / np.maximum(r_sum, 1e-4)), 0.0)
    pos_a = ra * np.maximum(0.0, ea)
    pos_v = rv * np.maximum(0.0, ev)
    rel_max_pos = np.maximum(pos_a, pos_v)
    rel_sum_pos = 0.5 * (pos_a + pos_v)
    return np.column_stack([weighted_ev, rel_max_pos, rel_sum_pos])


class BoundedReliabilityFusion:
    """Constrained nonnegative logistic fusion on bounded reliability-weighted features."""

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = l2_reg
        self.weights = np.array([1.0, 1.0, 0.5], dtype=np.float64)
        self.bias = -0.5

    def fit(
        self,
        p_a: np.ndarray,
        p_v: np.ndarray,
        q_a: np.ndarray,
        q_v: np.ndarray,
        labels: np.ndarray,
        usable_a: np.ndarray | None = None,
        usable_v: np.ndarray | None = None,
    ) -> "BoundedReliabilityFusion":
        x = build_bounded_reliability_features(p_a, p_v, q_a, q_v, usable_a=usable_a, usable_v=usable_v)
        y = np.asarray(labels, dtype=np.float64)

        def _loss(params: np.ndarray) -> float:
            w = params[:3]
            b = params[3]
            logits = np.clip(x @ w + b, -30.0, 30.0)
            # Numerically stable BCE
            bce = np.mean(np.logaddexp(0.0, logits) - y * logits)
            reg = 0.5 * self.l2_reg * float(np.sum(w**2)) / max(1, len(y))
            return float(bce + reg)

        res = minimize(
            _loss,
            x0=np.array([1.0, 1.0, 0.5, -0.5], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.0, 10.0), (0.0, 10.0), (0.0, 10.0), (-8.0, -0.05)],
        )
        self.weights = res.x[:3].copy()
        self.bias = float(res.x[3])
        return self

    def predict_proba(
        self,
        p_a: np.ndarray,
        p_v: np.ndarray,
        q_a: np.ndarray,
        q_v: np.ndarray,
        usable_a: np.ndarray | None = None,
        usable_v: np.ndarray | None = None,
    ) -> np.ndarray:
        x = build_bounded_reliability_features(p_a, p_v, q_a, q_v, usable_a=usable_a, usable_v=usable_v)
        logits = np.clip(x @ self.weights + self.bias, -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])


class QualityAwareFusionSuite:
    """Trains and calibrates all six fixed-backbone audio-visual fusion comparators on dev data."""

    COMPARATOR_NAMES = (
        "audio_only",
        "visual_only",
        "mean_fusion",
        "max_fusion",
        "learned_no_quality",
        "quality_aware",
        "reliability_weighted",
    )

    def __init__(
        self,
        seed: int = 42,
        use_mlp: bool = False,
        default_comparator: str = "max_fusion",
        min_audio_quality_for_clear: float = 0.35,
        min_video_quality_for_clear: float = 0.35,
    ) -> None:
        self.seed = seed
        self.use_mlp = use_mlp
        self.default_comparator = default_comparator
        self.scaler_no_q: Any = _AffineScaler()
        self.scaler_q: Any = _AffineScaler()
        self.model_no_q: Any = _LinearHead()
        self.model_q: Any = _LinearHead()
        self.model_rel = BoundedReliabilityFusion(l2_reg=1.0)

        self.audio_cal = PlattCalibrator()
        self.visual_cal = PlattCalibrator()
        self.thresholds: dict[str, float] = {}
        self.clear_thresholds: dict[str, float] = {}
        self.strong_audio_threshold: float = 0.85
        self.strong_visual_threshold: float = 0.85
        self.min_audio_quality_for_clear: float = float(min_audio_quality_for_clear)
        self.min_video_quality_for_clear: float = float(min_video_quality_for_clear)

    def fit(
        self,
        p_a_dev: np.ndarray,
        p_v_dev: np.ndarray,
        q_a_dev: np.ndarray,
        q_v_dev: np.ndarray,
        labels_dev: np.ndarray,
        target_fpr: float = 0.05,
        missing_stream_strong_fpr: float = 0.01,
    ) -> "QualityAwareFusionSuite":
        """Calibrate unimodal scores, fit learned fusion heads, and freeze dev-set FPR thresholds."""
        self._init_trainable_heads()
        y = np.asarray(labels_dev, dtype=int)
        self.audio_cal.fit(p_a_dev, y)
        self.visual_cal.fit(p_v_dev, y)

        pa_cal = self.audio_cal.transform(p_a_dev)
        pv_cal = self.visual_cal.transform(p_v_dev)

        x_no_q = self.scaler_no_q.fit_transform(build_no_quality_features(pa_cal, pv_cal))
        self.model_no_q.fit(x_no_q, y)

        x_q = self.scaler_q.fit_transform(build_quality_aware_features(pa_cal, pv_cal, q_a_dev, q_v_dev))
        self.model_q.fit(x_q, y)
        self.model_rel.fit(pa_cal, pv_cal, q_a_dev, q_v_dev, y)

        dev_scores = self.predict_all_comparators(p_a_dev, p_v_dev, q_a_dev, q_v_dev)
        for name, scores in dev_scores.items():
            self.thresholds[name] = find_threshold_at_fpr(scores, y, target_fpr=target_fpr)
            self.clear_thresholds[name] = min(
                self.thresholds[name] * 0.9,
                find_clear_threshold_at_fnr(scores, y, target_fnr=0.05),
            )

        self.strong_audio_threshold = find_threshold_at_fpr(pa_cal, y, target_fpr=missing_stream_strong_fpr)
        self.strong_visual_threshold = find_threshold_at_fpr(pv_cal, y, target_fpr=missing_stream_strong_fpr)
        return self

    def _init_trainable_heads(self) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler

        self.scaler_no_q = StandardScaler()
        self.scaler_q = StandardScaler()
        if self.use_mlp:
            self.model_no_q = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=600, random_state=self.seed)
            self.model_q = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=600, random_state=self.seed)
        else:
            self.model_no_q = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)
            self.model_q = LogisticRegression(C=1.0, max_iter=1000, random_state=self.seed)

    def fit_separate_partitions(
        self,
        p_a_fit: np.ndarray,
        p_v_fit: np.ndarray,
        q_a_fit: np.ndarray,
        q_v_fit: np.ndarray,
        labels_fit: np.ndarray,
        p_a_cal: np.ndarray,
        p_v_cal: np.ndarray,
        q_a_cal: np.ndarray,
        q_v_cal: np.ndarray,
        labels_cal: np.ndarray,
        target_fpr: float = 0.05,
        missing_stream_strong_fpr: float = 0.01,
        target_clear_fnr: float = 0.05,
        usable_a_fit: np.ndarray | None = None,
        usable_v_fit: np.ndarray | None = None,
        usable_a_cal: np.ndarray | None = None,
        usable_v_cal: np.ndarray | None = None,
    ) -> "QualityAwareFusionSuite":
        """Fit fusion learners on partition 1 and calibrate thresholds on disjoint partition 2."""
        self._init_trainable_heads()
        y_fit = np.asarray(labels_fit, dtype=int)
        y_cal = np.asarray(labels_cal, dtype=int)

        self.audio_cal.fit(p_a_fit, y_fit)
        self.visual_cal.fit(p_v_fit, y_fit)

        pa_fit_cal = self.audio_cal.transform(p_a_fit)
        pv_fit_cal = self.visual_cal.transform(p_v_fit)
        x_no_q = self.scaler_no_q.fit_transform(build_no_quality_features(pa_fit_cal, pv_fit_cal))
        self.model_no_q.fit(x_no_q, y_fit)

        x_q = self.scaler_q.fit_transform(build_quality_aware_features(pa_fit_cal, pv_fit_cal, q_a_fit, q_v_fit))
        self.model_q.fit(x_q, y_fit)

        self.model_rel.fit(
            pa_fit_cal, pv_fit_cal, q_a_fit, q_v_fit, y_fit,
            usable_a=usable_a_fit, usable_v=usable_v_fit,
        )

        cal_scores = self.predict_all_comparators(
            p_a_cal, p_v_cal, q_a_cal, q_v_cal,
            usable_a=usable_a_cal, usable_v=usable_v_cal,
        )
        for name, scores in cal_scores.items():
            self.thresholds[name] = find_threshold_at_fpr(scores, y_cal, target_fpr=target_fpr)
            self.clear_thresholds[name] = min(
                self.thresholds[name] * 0.95,
                find_clear_threshold_at_fnr(scores, y_cal, target_fnr=target_clear_fnr),
            )

        self.strong_audio_threshold = find_threshold_at_fpr(
            cal_scores["audio_only"], y_cal, target_fpr=missing_stream_strong_fpr
        )
        self.strong_visual_threshold = find_threshold_at_fpr(
            cal_scores["visual_only"], y_cal, target_fpr=missing_stream_strong_fpr
        )
        return self

    def predict_all_comparators(
        self,
        p_a: np.ndarray,
        p_v: np.ndarray,
        q_a: np.ndarray,
        q_v: np.ndarray,
        usable_a: np.ndarray | None = None,
        usable_v: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Score a batch across all fusion comparators using calibrated unimodal inputs."""
        pa_cal = self.audio_cal.transform(p_a)
        pv_cal = self.visual_cal.transform(p_v)

        x_no_q = self.scaler_no_q.transform(build_no_quality_features(pa_cal, pv_cal))
        x_q = self.scaler_q.transform(build_quality_aware_features(pa_cal, pv_cal, q_a, q_v))

        return {
            "audio_only": pa_cal,
            "visual_only": pv_cal,
            "mean_fusion": 0.5 * (pa_cal + pv_cal),
            "max_fusion": np.maximum(pa_cal, pv_cal),
            "learned_no_quality": self.model_no_q.predict_proba(x_no_q)[:, 1],
            "quality_aware": self.model_q.predict_proba(x_q)[:, 1],
            "reliability_weighted": self.model_rel.predict_proba(
                pa_cal, pv_cal, q_a, q_v, usable_a=usable_a, usable_v=usable_v
            )[:, 1],
        }

    def decide_clip(
        self,
        p_a: float | None,
        p_v: float | None,
        q_a: float,
        q_v: float,
        usable_audio: bool,
        usable_video: bool,
        uncertainty_cutoff: float = 0.55,
        min_quality_for_auto_clear: float | None = None,
        min_audio_quality_for_clear: float | None = None,
        min_video_quality_for_clear: float | None = None,
        policy_mode: Literal["fixed", "legacy"] = "fixed",
    ) -> ClipDecision:
        """Apply three-way outcome logic including missing/unusable-stream and low-quality deferral."""
        qa_floor = float(
            min_audio_quality_for_clear
            if min_audio_quality_for_clear is not None
            else (min_quality_for_auto_clear if min_quality_for_auto_clear is not None else self.min_audio_quality_for_clear)
        )
        qv_floor = float(
            min_video_quality_for_clear
            if min_video_quality_for_clear is not None
            else (min_quality_for_auto_clear if min_quality_for_auto_clear is not None else self.min_video_quality_for_clear)
        )

        if not usable_audio and not usable_video:
            return ClipDecision(
                outcome="needs_review",
                fused_score=0.5,
                uncertainty=1.0,
                analyzed_streams="none",
                audio_score=None,
                visual_score=None,
                audio_quality=float(q_a),
                video_quality=float(q_v),
                usable_audio=False,
                usable_video=False,
                rationale="Neither audio nor face track met minimum usability criteria.",
            )

        if usable_audio and not usable_video:
            pa = float(self.audio_cal.transform(np.array([p_a if p_a is not None else 0.5]))[0])
            strong_ok = pa >= self.strong_audio_threshold and (policy_mode == "legacy" or q_a >= qa_floor)
            if strong_ok:
                return ClipDecision(
                    outcome="suspected_manipulation",
                    fused_score=pa,
                    uncertainty=0.15,
                    analyzed_streams="audio_only",
                    audio_score=pa,
                    visual_score=None,
                    audio_quality=float(q_a),
                    video_quality=float(q_v),
                    usable_audio=True,
                    usable_video=False,
                    rationale=(
                        "Visual face track unavailable/unusable, but usable audio triggered the "
                        "high-precision single-stream flag."
                    ),
                )
            reason = (
                f"Only audio was analyzed (visual track unavailable); audio quality (q_a={q_a:.3f} < {qa_floor:.2f}) "
                if (policy_mode == "fixed" and q_a < qa_floor)
                else "Only audio was analyzed (visual track unavailable); audio was not strongly positive, "
            )
            return ClipDecision(
                outcome="needs_review",
                fused_score=pa,
                uncertainty=0.85,
                analyzed_streams="audio_only",
                audio_score=pa,
                visual_score=None,
                audio_quality=float(q_a),
                video_quality=float(q_v),
                usable_audio=True,
                usable_video=False,
                rationale=reason + "so clip is deferred to avoid missing a visual-only forgery.",
            )

        if usable_video and not usable_audio:
            pv = float(self.visual_cal.transform(np.array([p_v if p_v is not None else 0.5]))[0])
            strong_ok = pv >= self.strong_visual_threshold and (policy_mode == "legacy" or q_v >= qv_floor)
            if strong_ok:
                return ClipDecision(
                    outcome="suspected_manipulation",
                    fused_score=pv,
                    uncertainty=0.15,
                    analyzed_streams="visual_only",
                    audio_score=None,
                    visual_score=pv,
                    audio_quality=float(q_a),
                    video_quality=float(q_v),
                    usable_audio=False,
                    usable_video=True,
                    rationale=(
                        "Audio stream missing/unusable, but usable face track triggered the "
                        "high-precision single-stream flag."
                    ),
                )
            reason = (
                f"Only visual face track was analyzed (audio missing/unusable); face quality (q_v={q_v:.3f} < {qv_floor:.2f}) "
                if (policy_mode == "fixed" and q_v < qv_floor)
                else "Only visual face track was analyzed (audio missing/unusable); visual evidence was not strongly positive, "
            )
            return ClipDecision(
                outcome="needs_review",
                fused_score=pv,
                uncertainty=0.85,
                analyzed_streams="visual_only",
                audio_score=None,
                visual_score=pv,
                audio_quality=float(q_a),
                video_quality=float(q_v),
                usable_audio=False,
                usable_video=True,
                rationale=reason + "so clip is deferred to avoid missing an audio-only forgery.",
            )

        # Both streams usable
        pa_arr = np.array([float(p_a if p_a is not None else 0.5)])
        pv_arr = np.array([float(p_v if p_v is not None else 0.5)])
        qa_arr = np.array([float(q_a)])
        qv_arr = np.array([float(q_v)])
        scores = self.predict_all_comparators(pa_arr, pv_arr, qa_arr, qv_arr)
        comp_name = self.default_comparator if self.default_comparator in scores else "max_fusion"
        fused = float(scores[comp_name][0])
        pa_cal = float(scores["audio_only"][0])
        pv_cal = float(scores["visual_only"][0])
        thresh = self.thresholds.get(comp_name, 0.5)
        clear_thresh = self.clear_thresholds.get(comp_name, min(0.50, thresh * 0.70))

        unc = float(
            compute_uncertainty_score(
                np.array([fused]),
                decision_threshold=thresh,
                audio_quality=qa_arr,
                video_quality=qv_arr,
            )[0]
        )

        if policy_mode == "legacy":
            legacy_q_floor = float(min_quality_for_auto_clear if min_quality_for_auto_clear is not None else 0.35)
            if fused >= thresh and unc <= uncertainty_cutoff:
                outcome: DecisionOutcome = "suspected_manipulation"
                rationale = f"Audio-visual fusion ({comp_name}) exceeded calibrated manipulation threshold."
            elif fused < thresh and unc <= uncertainty_cutoff and min(q_a, q_v) >= legacy_q_floor:
                outcome = "no_manipulation_detected"
                rationale = "Both streams passed quality checks with no manipulation detected."
            else:
                outcome = "needs_review"
                rationale = "Deferred for human review due to borderline fusion confidence or degraded stream quality."
        else:
            # Fixed policy:
            # 1) High-precision positive threshold flags when dominant/driving stream has adequate quality
            # 2) Auto-clear ONLY when fused <= tau_neg AND BOTH streams clear their quality floors
            if comp_name == "max_fusion":
                flag_q_ok = (q_a >= qa_floor) if pa_cal >= pv_cal else (q_v >= qv_floor)
            else:
                flag_q_ok = max(q_a, q_v) >= min(qa_floor, qv_floor)

            both_q_ok = (q_a >= qa_floor) and (q_v >= qv_floor)

            if fused >= thresh and flag_q_ok:
                outcome = "suspected_manipulation"
                unc = float(max(0.0, 1.0 - (fused - thresh) / max(1e-4, 1.0 - thresh)) * 0.4)
                rationale = (
                    f"Audio-visual fusion ({comp_name}={fused:.4f} >= tau_pos={thresh:.4f}) "
                    "exceeded calibrated manipulation threshold on usable-quality evidence."
                )
            elif fused <= clear_thresh and both_q_ok:
                outcome = "no_manipulation_detected"
                unc = float(max(0.0, fused / max(1e-4, clear_thresh)) * 0.35)
                rationale = (
                    f"Both streams cleared quality floors (q_a={q_a:.3f}>={qa_floor:.2f}, "
                    f"q_v={q_v:.3f}>={qv_floor:.2f}) and fused score ({fused:.4f} <= tau_neg={clear_thresh:.4f}) "
                    "was below the manipulation clear cutoff; this does not prove authenticity and reflects within-dataset LAV-DF calibration."
                )
            else:
                outcome = "needs_review"
                reasons = []
                if not both_q_ok:
                    if q_a < qa_floor:
                        reasons.append(f"low audio quality (q_a={q_a:.3f} < {qa_floor:.2f})")
                    if q_v < qv_floor:
                        reasons.append(f"low face-track quality (q_v={q_v:.3f} < {qv_floor:.2f})")
                if fused >= thresh and not flag_q_ok:
                    reasons.append(f"positive score ({fused:.4f}) on degraded stream")
                elif clear_thresh < fused < thresh:
                    reasons.append(f"borderline score ({fused:.4f} in ({clear_thresh:.4f}, {thresh:.4f}))")
                rationale = "Deferred for human review due to " + " and ".join(reasons) + "."

        return ClipDecision(
            outcome=outcome,
            fused_score=fused,
            uncertainty=unc,
            analyzed_streams="audio_and_visual",
            audio_score=pa_cal,
            visual_score=pv_cal,
            audio_quality=float(q_a),
            video_quality=float(q_v),
            usable_audio=True,
            usable_video=True,
            rationale=rationale,
        )

    def save_state(self, path: str | Path) -> Path:
        """Serialize fitted calibrators, scalers, fusion weights, and frozen thresholds to JSON."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed": self.seed,
            "use_mlp": self.use_mlp,
            "default_comparator": self.default_comparator,
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "clear_thresholds": {k: float(v) for k, v in self.clear_thresholds.items()},
            "strong_audio_threshold": float(self.strong_audio_threshold),
            "strong_visual_threshold": float(self.strong_visual_threshold),
            "min_audio_quality_for_clear": float(self.min_audio_quality_for_clear),
            "min_video_quality_for_clear": float(self.min_video_quality_for_clear),
            "audio_cal": {
                "coef": self.audio_cal.model.coef_.tolist(),
                "intercept": self.audio_cal.model.intercept_.tolist(),
                "classes": self.audio_cal.model.classes_.tolist(),
            },
            "visual_cal": {
                "coef": self.visual_cal.model.coef_.tolist(),
                "intercept": self.visual_cal.model.intercept_.tolist(),
                "classes": self.visual_cal.model.classes_.tolist(),
            },
            "scaler_no_q": {
                "mean": self.scaler_no_q.mean_.tolist(),
                "scale": self.scaler_no_q.scale_.tolist(),
                "var": self.scaler_no_q.var_.tolist(),
            },
            "scaler_q": {
                "mean": self.scaler_q.mean_.tolist(),
                "scale": self.scaler_q.scale_.tolist(),
                "var": self.scaler_q.var_.tolist(),
            },
            "model_no_q": {
                "coef": self.model_no_q.coef_.tolist(),
                "intercept": self.model_no_q.intercept_.tolist(),
                "classes": self.model_no_q.classes_.tolist(),
            },
            "model_q": {
                "coef": self.model_q.coef_.tolist(),
                "intercept": self.model_q.intercept_.tolist(),
                "classes": self.model_q.classes_.tolist(),
            },
            "model_rel": {
                "weights": self.model_rel.weights.tolist(),
                "bias": float(self.model_rel.bias),
            },
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_p

    @classmethod
    def load_state(cls, path: str | Path) -> "QualityAwareFusionSuite":
        """Restore a frozen QualityAwareFusionSuite from JSON without re-fitting."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        suite = cls(
            seed=int(data.get("seed", 42)),
            use_mlp=bool(data.get("use_mlp", False)),
            default_comparator=str(data.get("default_comparator", "max_fusion")),
        )
        suite.thresholds = {k: float(v) for k, v in data["thresholds"].items()}
        suite.clear_thresholds = {k: float(v) for k, v in data.get("clear_thresholds", {}).items()}
        suite.strong_audio_threshold = float(data["strong_audio_threshold"])
        suite.strong_visual_threshold = float(data["strong_visual_threshold"])
        suite.min_audio_quality_for_clear = float(data.get("min_audio_quality_for_clear", 0.35))
        suite.min_video_quality_for_clear = float(data.get("min_video_quality_for_clear", 0.35))

        for cal, key in ((suite.audio_cal, "audio_cal"), (suite.visual_cal, "visual_cal")):
            cal.model.coef_ = np.array(data[key]["coef"], dtype=np.float64)
            cal.model.intercept_ = np.array(data[key]["intercept"], dtype=np.float64)
            cal.model.classes_ = np.array(data[key]["classes"], dtype=int)
            cal._is_fit = True

        for sc, key in ((suite.scaler_no_q, "scaler_no_q"), (suite.scaler_q, "scaler_q")):
            sc.mean_ = np.array(data[key]["mean"], dtype=np.float64)
            sc.scale_ = np.array(data[key]["scale"], dtype=np.float64)
            sc.var_ = np.array(data[key]["var"], dtype=np.float64)
            sc.n_features_in_ = len(sc.mean_)

        for mod, key in ((suite.model_no_q, "model_no_q"), (suite.model_q, "model_q")):
            mod.coef_ = np.array(data[key]["coef"], dtype=np.float64)
            mod.intercept_ = np.array(data[key]["intercept"], dtype=np.float64)
            mod.classes_ = np.array(data[key]["classes"], dtype=int)

        suite.model_rel.weights = np.array(data["model_rel"]["weights"], dtype=np.float64)
        suite.model_rel.bias = float(data["model_rel"]["bias"])
        return suite


def audit_quality_shortcut(q_a: np.ndarray, q_v: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Verify that stream quality covariates alone do not trivially predict forgery labels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    x = np.column_stack([q_a, q_v])
    y = np.asarray(labels, dtype=int)
    if len(np.unique(y)) < 2:
        return {"quality_only_auroc": 0.5}
    clf = LogisticRegression(max_iter=500, random_state=42)
    clf.fit(x, y)
    probs = clf.predict_proba(x)[:, 1]
    return {"quality_only_auroc": float(roc_auc_score(y, probs))}
