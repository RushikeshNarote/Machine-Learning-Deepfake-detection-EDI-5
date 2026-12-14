"""Evaluation metrics for unimodal generalization, PR-AUC, fixed-FPR recall, deferral, and bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from deepfake_fusion.fusion.calibration import (
    compute_uncertainty_score,
    fit_deferral_cutoff_for_coverage,
)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) from continuous manipulation scores."""
    from sklearn.metrics import roc_curve

    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute AUROC with safe single-class guard."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(labels, dtype=int)
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)))


def compute_pr_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float, int, int]:
    """Compute PR-AUC (Average Precision) along with positive and negative sample counts."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(labels, dtype=int)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float(n_pos / max(1, len(y))), n_pos, n_neg
    ap = float(average_precision_score(y, np.asarray(scores, dtype=np.float64)))
    return ap, n_pos, n_neg


def compute_fpr_tpr_at_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Compute actual FPR on negatives and recall (TPR) on positives at a frozen threshold."""
    y = np.asarray(labels, dtype=int)
    preds = np.asarray(scores, dtype=np.float64) >= threshold
    neg_mask = y == 0
    pos_mask = y == 1
    actual_fpr = float(np.mean(preds[neg_mask])) if np.any(neg_mask) else 0.0
    recall = float(np.mean(preds[pos_mask])) if np.any(pos_mask) else 0.0
    return actual_fpr, recall


def compute_fixed_fpr_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    manipulation_types: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute AUROC, PR-AUC, EER, actual FPR, and stratified recall across manipulation types."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    mtypes = np.asarray(manipulation_types, dtype=str)
    preds = s >= threshold
    pos_mask = y == 1
    actual_fpr, overall_recall = compute_fpr_tpr_at_threshold(s, y, threshold)
    pr_auc, n_pos, n_neg = compute_pr_auc(s, y)

    def _subset_recall(tag: str) -> float:
        mask = pos_mask & (mtypes == tag)
        return float(np.mean(preds[mask])) if np.any(mask) else float("nan")

    return {
        "n_total": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": compute_auroc(s, y),
        "pr_auc": pr_auc,
        "eer": compute_eer(s, y),
        "threshold": float(threshold),
        "actual_fpr": actual_fpr,
        "overall_recall": overall_recall,
        "recall_audio_only": _subset_recall("audio_only"),
        "recall_visual_only": _subset_recall("visual_only"),
        "recall_dual_stream": _subset_recall("dual_stream"),
    }


def evaluate_coverage_and_deferral(
    dev_scores: np.ndarray,
    dev_labels: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_manipulation_types: np.ndarray,
    threshold: float,
    coverage_targets: list[float],
    dev_q_a: np.ndarray | None = None,
    dev_q_v: np.ndarray | None = None,
    test_q_a: np.ndarray | None = None,
    test_q_v: np.ndarray | None = None,
    test_usable_a: np.ndarray | None = None,
    test_usable_v: np.ndarray | None = None,
) -> list[dict[str, float]]:
    """Evaluate selective risk (error rate on auto-decided clips) and deferral rate at matched coverage."""
    dev_unc = compute_uncertainty_score(
        dev_scores,
        decision_threshold=threshold,
        audio_quality=dev_q_a,
        video_quality=dev_q_v,
    )
    test_unc = compute_uncertainty_score(
        test_scores,
        decision_threshold=threshold,
        audio_quality=test_q_a,
        video_quality=test_q_v,
        usable_audio=test_usable_a,
        usable_video=test_usable_v,
    )

    y = np.asarray(test_labels, dtype=int)
    s = np.asarray(test_scores, dtype=np.float64)
    mtypes = np.asarray(test_manipulation_types, dtype=str)
    preds = (s >= threshold).astype(int)

    hidden_audio_only = (
        (mtypes == "audio_only") & (~np.asarray(test_usable_a, dtype=bool))
        if test_usable_a is not None
        else np.zeros(len(y), dtype=bool)
    )
    hidden_visual_only = (
        (mtypes == "visual_only") & (~np.asarray(test_usable_v, dtype=bool))
        if test_usable_v is not None
        else np.zeros(len(y), dtype=bool)
    )
    hidden_single_stream_fake = hidden_audio_only | hidden_visual_only

    rows: list[dict[str, float]] = []
    for target_cov in coverage_targets:
        cutoff = fit_deferral_cutoff_for_coverage(dev_unc, target_cov)
        if test_usable_a is not None and test_usable_v is not None and target_cov < 1.0:
            one_missing = (~np.asarray(test_usable_a, dtype=bool)) ^ (~np.asarray(test_usable_v, dtype=bool))
            both_missing = (~np.asarray(test_usable_a, dtype=bool)) & (~np.asarray(test_usable_v, dtype=bool))
            auto_mask = (test_unc <= cutoff) & (~both_missing) & (~(one_missing & (preds == 0)))
        else:
            auto_mask = test_unc <= cutoff

        actual_cov = float(np.mean(auto_mask))
        deferral_rate = 1.0 - actual_cov
        if np.any(auto_mask):
            auto_error_rate = float(np.mean(preds[auto_mask] != y[auto_mask]))
            auto_fnr = float(np.mean(preds[auto_mask & (y == 1)] == 0)) if np.any(auto_mask & (y == 1)) else 0.0
            auto_fpr = float(np.mean(preds[auto_mask & (y == 0)] == 1)) if np.any(auto_mask & (y == 0)) else 0.0
        else:
            auto_error_rate = 0.0
            auto_fnr = 0.0
            auto_fpr = 0.0

        hidden_defer_rate = (
            float(np.mean(~auto_mask[hidden_single_stream_fake]))
            if np.any(hidden_single_stream_fake)
            else float("nan")
        )
        rows.append(
            {
                "target_coverage": float(target_cov),
                "actual_coverage": actual_cov,
                "deferral_rate": deferral_rate,
                "selective_error_rate": auto_error_rate,
                "selective_fpr": auto_fpr,
                "selective_fnr": auto_fnr,
                "hidden_forged_stream_defer_rate": hidden_defer_rate,
            }
        )
    return rows


def grouped_paired_bootstrap_ci(
    scores_baseline: np.ndarray,
    scores_proposed: np.ndarray,
    labels: np.ndarray,
    group_ids: np.ndarray,
    manipulation_types: np.ndarray,
    threshold_baseline: float,
    threshold_proposed: float,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute source/identity-grouped paired bootstrap 95% CIs for (proposed - baseline)."""
    sb = np.asarray(scores_baseline, dtype=np.float64)
    sp = np.asarray(scores_proposed, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    gids = np.asarray(group_ids, dtype=str)
    mtypes = np.asarray(manipulation_types, dtype=str)

    group_to_idx: dict[str, np.ndarray] = {}
    grouped = defaultdict(list)
    for i, g in enumerate(gids):
        grouped[g].append(i)
    for g, idxs in grouped.items():
        group_to_idx[g] = np.array(idxs, dtype=int)
    unique_groups = sorted(group_to_idx.keys())
    n_groups = len(unique_groups)

    def _compute_diffs(idx: np.ndarray) -> dict[str, float]:
        mb = compute_fixed_fpr_metrics(sb[idx], y[idx], mtypes[idx], threshold_baseline)
        mp = compute_fixed_fpr_metrics(sp[idx], y[idx], mtypes[idx], threshold_proposed)
        return {
            "delta_auroc": mp["auroc"] - mb["auroc"],
            "delta_pr_auc": mp["pr_auc"] - mb["pr_auc"],
            "delta_overall_recall": mp["overall_recall"] - mb["overall_recall"],
            "delta_recall_audio_only": mp["recall_audio_only"] - mb["recall_audio_only"],
            "delta_recall_visual_only": mp["recall_visual_only"] - mb["recall_visual_only"],
        }

    point = _compute_diffs(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        if len(np.unique(y[idx])) < 2:
            continue
        diffs = _compute_diffs(idx)
        for k, val in diffs.items():
            if not np.isnan(val):
                boot_vals[k].append(float(val))

    summary: dict[str, dict[str, float]] = {}
    for k, vals in boot_vals.items():
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            ci_low = float(np.percentile(arr, 2.5))
            ci_high = float(np.percentile(arr, 97.5))
            std = float(np.std(arr))
        else:
            ci_low = ci_high = std = float("nan")
        summary[k] = {
            "point_diff": float(point[k]),
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "boot_std": std,
            "n_groups": n_groups,
            "n_boot_valid": len(vals),
        }
    return summary
