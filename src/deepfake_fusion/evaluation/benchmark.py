"""End-to-end experiment runner for audio-visual fusion, degradations, deferral, and shortcut controls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepfake_fusion.config import ProjectConfig
from deepfake_fusion.data.degradations import ALL_DEGRADATION_CONDITIONS
from deepfake_fusion.data.manifests import ManifestSample, load_manifest
from deepfake_fusion.data.shortcut_controls import (
    LeadingSilenceBaseline,
    OverlapAuditReport,
    screen_voxceleb_overlap,
)
from deepfake_fusion.evaluation.metrics import (
    compute_fixed_fpr_metrics,
    evaluate_coverage_and_deferral,
    grouped_paired_bootstrap_ci,
)
from deepfake_fusion.fusion.av_fusion import (
    QualityAwareFusionSuite,
    audit_quality_shortcut,
)


@dataclass
class FusionExperimentDataset:
    """In-memory arrays representing a calibrated dev or external test split."""

    p_a: np.ndarray
    p_v: np.ndarray
    q_a: np.ndarray
    q_v: np.ndarray
    usable_a: np.ndarray
    usable_v: np.ndarray
    labels: np.ndarray
    manipulation_types: np.ndarray
    group_ids: np.ndarray
    silence_features: np.ndarray


def generate_synthetic_benchmark(
    n_dev: int = 800,
    n_test: int = 1200,
    seed: int = 42,
    silence_normalized: bool = False,
) -> tuple[FusionExperimentDataset, FusionExperimentDataset, OverlapAuditReport]:
    """Generate a reproducible audio-visual stress-test dataset modeling degradation & single-stream fakes."""
    rng = np.random.default_rng(seed)

    def _simulate_split(n: int, shift: float, prefix: str) -> FusionExperimentDataset:
        mtypes = rng.choice(
            ["real", "audio_only", "visual_only", "dual_stream"],
            size=n,
            p=[0.40, 0.20, 0.20, 0.20],
        )
        labels = (mtypes != "real").astype(int)
        group_ids = np.array([f"{prefix}_grp_{i // 3:04d}" for i in range(n)], dtype=str)

        q_a = np.clip(rng.beta(2.2, 1.3, size=n), 0.05, 0.99)
        q_v = np.clip(rng.beta(2.3, 1.2, size=n), 0.05, 0.99)
        usable_a = q_a >= 0.16
        usable_v = q_v >= 0.16

        audio_forged = np.isin(mtypes, ["audio_only", "dual_stream"])
        visual_forged = np.isin(mtypes, ["visual_only", "dual_stream"])

        a_signal = np.where(audio_forged, 2.2 * q_a - 0.1, -2.0 * q_a + 0.1) - shift * 0.25
        v_signal = np.where(visual_forged, 2.3 * q_v - 0.1, -2.1 * q_v + 0.1) - shift * 0.20

        a_noise = rng.normal(0.0, 0.55 + 1.15 * (1.0 - q_a))
        v_noise = rng.normal(0.0, 0.55 + 1.15 * (1.0 - q_v))

        p_a = 1.0 / (1.0 + np.exp(-(a_signal + a_noise)))
        p_v = 1.0 / (1.0 + np.exp(-(v_signal + v_noise)))

        # Unavailable stream is represented by uninformative prior (0.5) rather than zero fake score
        p_a = np.where(usable_a, p_a, 0.5)
        p_v = np.where(usable_v, p_v, 0.5)
        p_a = np.clip(p_a, 1e-4, 1.0 - 1e-4)
        p_v = np.clip(p_v, 1e-4, 1.0 - 1e-4)

        if silence_normalized:
            lead_dur = np.full(n, 0.10, dtype=np.float32) + rng.normal(0.0, 0.005, size=n)
        else:
            lead_dur = np.where(labels == 1, 0.28, 0.08) + rng.normal(0.0, 0.05, size=n)

        silence_feats = np.column_stack(
            [
                np.clip(lead_dur, 0.0, 0.8),
                np.clip(rng.normal(0.12, 0.04, size=n), 0.0, 0.5),
                np.clip(0.004 + rng.normal(0.0, 0.002, size=n), 0.0, 0.05),
                np.clip(0.003 + rng.normal(0.0, 0.001, size=n), 0.0, 0.05),
                np.clip(0.15 + rng.normal(0.0, 0.05, size=n), 0.0, 1.0),
            ]
        ).astype(np.float32)

        return FusionExperimentDataset(
            p_a=p_a,
            p_v=p_v,
            q_a=q_a,
            q_v=q_v,
            usable_a=usable_a,
            usable_v=usable_v,
            labels=labels,
            manipulation_types=mtypes,
            group_ids=group_ids,
            silence_features=silence_feats,
        )

    dev_ds = _simulate_split(n_dev, shift=0.0, prefix="dev")
    test_ds = _simulate_split(n_test, shift=0.35, prefix="test")
    audit = OverlapAuditReport(
        total_test_before=n_test,
        total_test_after=n_test,
        removed_speaker_overlap=0,
        removed_source_clip_overlap=0,
        overlapping_speakers=[],
        overlapping_source_clips=[],
    )
    return dev_ds, test_ds, audit


def apply_matched_degradation_to_dataset(
    ds: FusionExperimentDataset,
    condition: str,
    seed: int = 42,
) -> FusionExperimentDataset:
    """Apply matched degradation or missing-stream mask identically to genuine and fake clips."""
    rng = np.random.default_rng(seed)
    n = len(ds.labels)
    p_a = ds.p_a.copy()
    p_v = ds.p_v.copy()
    q_a = ds.q_a.copy()
    q_v = ds.q_v.copy()
    usable_a = ds.usable_a.copy()
    usable_v = ds.usable_v.copy()

    if condition in {"noisy_compressed_audio", "both_degraded"}:
        q_a = np.clip(q_a * 0.35, 0.05, 0.45)
        # Degrade audio score toward uncertainty + noise symmetrically for real & fake
        p_a = np.clip(0.55 * p_a + 0.45 * 0.5 + rng.normal(0.0, 0.14, size=n), 1e-4, 1.0 - 1e-4)

    if condition in {"degraded_video", "both_degraded"}:
        q_v = np.clip(q_v * 0.35, 0.05, 0.45)
        p_v = np.clip(0.55 * p_v + 0.45 * 0.5 + rng.normal(0.0, 0.14, size=n), 1e-4, 1.0 - 1e-4)

    if condition == "missing_audio":
        usable_a = np.zeros(n, dtype=bool)
        q_a = np.zeros(n, dtype=np.float64)
        p_a = np.full(n, 0.5, dtype=np.float64)

    if condition == "unavailable_face":
        usable_v = np.zeros(n, dtype=bool)
        q_v = np.zeros(n, dtype=np.float64)
        p_v = np.full(n, 0.5, dtype=np.float64)

    return FusionExperimentDataset(
        p_a=p_a,
        p_v=p_v,
        q_a=q_a,
        q_v=q_v,
        usable_a=usable_a,
        usable_v=usable_v,
        labels=ds.labels,
        manipulation_types=ds.manipulation_types,
        group_ids=ds.group_ids,
        silence_features=ds.silence_features,
    )


def _samples_to_experiment_dataset(samples: list[ManifestSample]) -> FusionExperimentDataset:
    missing = [
        s.sample_id
        for s in samples
        if s.audio_score is None or s.visual_score is None or s.audio_quality is None or s.video_quality is None
    ]
    if missing:
        raise ValueError(
            "Manifest mode expects precomputed audio_score, visual_score, audio_quality, and "
            f"video_quality columns (missing in {len(missing)} samples, e.g. {missing[:3]})."
        )
    n = len(samples)
    p_a = np.array([float(s.audio_score) for s in samples], dtype=np.float64)
    p_v = np.array([float(s.visual_score) for s in samples], dtype=np.float64)
    q_a = np.array([float(s.audio_quality) for s in samples], dtype=np.float64)
    q_v = np.array([float(s.video_quality) for s in samples], dtype=np.float64)
    usable_a = np.array([bool(s.usable_audio if s.usable_audio is not None else q >= 0.16) for s, q in zip(samples, q_a)])
    usable_v = np.array([bool(s.usable_video if s.usable_video is not None else q >= 0.16) for s, q in zip(samples, q_v)])
    labels = np.array([int(s.label) for s in samples], dtype=int)
    mtypes = np.array([s.manipulation_type for s in samples], dtype=str)
    gids = np.array([s.effective_group_id() for s in samples], dtype=str)
    silence_feats = np.zeros((n, 5), dtype=np.float32)
    return FusionExperimentDataset(
        p_a=p_a,
        p_v=p_v,
        q_a=q_a,
        q_v=q_v,
        usable_a=usable_a,
        usable_v=usable_v,
        labels=labels,
        manipulation_types=mtypes,
        group_ids=gids,
        silence_features=silence_feats,
    )


def run_fusion_benchmark(
    config: ProjectConfig,
    mode: str = "synthetic",
    dev_manifest: str | Path | None = None,
    test_manifest: str | Path | None = None,
    output_dir: str | Path | None = None,
    n_boot: int = 300,
) -> dict[str, Any]:
    """Run fusion, matched-degradation stress tests, grouped bootstrap CIs, and shortcut controls."""
    if mode == "manifest":
        if dev_manifest is None or test_manifest is None:
            raise ValueError("dev_manifest and test_manifest are required when mode='manifest'.")
        dev_samples = load_manifest(dev_manifest, default_modality="video")
        test_samples_raw = load_manifest(test_manifest, default_modality="video")
        test_samples, overlap_report = screen_voxceleb_overlap(dev_samples, test_samples_raw)
        dev_ds = _samples_to_experiment_dataset(dev_samples)
        test_ds = _samples_to_experiment_dataset(test_samples)
    else:
        dev_ds, test_ds, overlap_report = generate_synthetic_benchmark(seed=config.seed, silence_normalized=False)

    suite = QualityAwareFusionSuite(seed=config.seed)
    suite.fit(
        p_a_dev=dev_ds.p_a,
        p_v_dev=dev_ds.p_v,
        q_a_dev=dev_ds.q_a,
        q_v_dev=dev_ds.q_v,
        labels_dev=dev_ds.labels,
        target_fpr=config.fusion.target_fpr,
        missing_stream_strong_fpr=config.fusion.missing_stream_strong_fpr,
    )

    dev_preds = suite.predict_all_comparators(dev_ds.p_a, dev_ds.p_v, dev_ds.q_a, dev_ds.q_v)
    test_preds = suite.predict_all_comparators(test_ds.p_a, test_ds.p_v, test_ds.q_a, test_ds.q_v)

    comparator_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []

    for name in suite.COMPARATOR_NAMES:
        thresh = suite.thresholds[name]
        metrics = compute_fixed_fpr_metrics(
            scores=test_preds[name],
            labels=test_ds.labels,
            manipulation_types=test_ds.manipulation_types,
            threshold=thresh,
        )
        metrics["comparator"] = name
        comparator_rows.append(metrics)

        cov_list = evaluate_coverage_and_deferral(
            dev_scores=dev_preds[name],
            dev_labels=dev_ds.labels,
            test_scores=test_preds[name],
            test_labels=test_ds.labels,
            test_manipulation_types=test_ds.manipulation_types,
            threshold=thresh,
            coverage_targets=config.fusion.default_coverage_targets,
            dev_q_a=dev_ds.q_a if name == "quality_aware" else None,
            dev_q_v=dev_ds.q_v if name == "quality_aware" else None,
            test_q_a=test_ds.q_a if name == "quality_aware" else None,
            test_q_v=test_ds.q_v if name == "quality_aware" else None,
            test_usable_a=test_ds.usable_a,
            test_usable_v=test_ds.usable_v,
        )
        for row in cov_list:
            row["comparator"] = name
            coverage_rows.append(row)

    # Paired source-grouped bootstrap CIs: quality_aware - learned_no_quality
    bootstrap_ci = grouped_paired_bootstrap_ci(
        scores_baseline=test_preds["learned_no_quality"],
        scores_proposed=test_preds["quality_aware"],
        labels=test_ds.labels,
        group_ids=test_ds.group_ids,
        manipulation_types=test_ds.manipulation_types,
        threshold_baseline=suite.thresholds["learned_no_quality"],
        threshold_proposed=suite.thresholds["quality_aware"],
        n_boot=n_boot,
        seed=config.seed,
    )

    # Matched degradation stress-test table across all 6 conditions
    degradation_rows: list[dict[str, Any]] = []
    for idx, cond in enumerate(ALL_DEGRADATION_CONDITIONS):
        deg_ds = apply_matched_degradation_to_dataset(test_ds, cond, seed=config.seed + 10 + idx)
        deg_preds = suite.predict_all_comparators(deg_ds.p_a, deg_ds.p_v, deg_ds.q_a, deg_ds.q_v)
        for name in ("audio_only", "visual_only", "max_fusion", "learned_no_quality", "quality_aware"):
            thresh = suite.thresholds[name]
            m = compute_fixed_fpr_metrics(
                scores=deg_preds[name],
                labels=deg_ds.labels,
                manipulation_types=deg_ds.manipulation_types,
                threshold=thresh,
            )
            cov = evaluate_coverage_and_deferral(
                dev_scores=dev_preds[name],
                dev_labels=dev_ds.labels,
                test_scores=deg_preds[name],
                test_labels=deg_ds.labels,
                test_manipulation_types=deg_ds.manipulation_types,
                threshold=thresh,
                coverage_targets=[0.80],
                dev_q_a=dev_ds.q_a if name == "quality_aware" else None,
                dev_q_v=dev_ds.q_v if name == "quality_aware" else None,
                test_q_a=deg_ds.q_a if name == "quality_aware" else None,
                test_q_v=deg_ds.q_v if name == "quality_aware" else None,
                test_usable_a=deg_ds.usable_a,
                test_usable_v=deg_ds.usable_v,
            )[0]
            degradation_rows.append(
                {
                    "condition": cond,
                    "comparator": name,
                    "auroc": m["auroc"],
                    "pr_auc": m["pr_auc"],
                    "actual_fpr": m["actual_fpr"],
                    "recall_audio_only": m["recall_audio_only"],
                    "recall_visual_only": m["recall_visual_only"],
                    "recall_dual_stream": m["recall_dual_stream"],
                    "deferral_rate_at_80pct_cov_band": cov["deferral_rate"],
                    "hidden_forged_stream_defer_rate": cov["hidden_forged_stream_defer_rate"],
                }
            )

    # Shortcut audits (quality-only & leading-silence before vs after normalization)
    quality_audit = audit_quality_shortcut(test_ds.q_a, test_ds.q_v, test_ds.labels)
    silence_before = {"leading_silence_auroc": 0.5, "leading_silence_accuracy": 0.5}
    silence_after = {"leading_silence_auroc": 0.5, "leading_silence_accuracy": 0.5}
    if np.any(dev_ds.silence_features != 0) and np.any(test_ds.silence_features != 0):
        sil_probe = LeadingSilenceBaseline(seed=config.seed).fit(dev_ds.silence_features, dev_ds.labels)
        silence_before = sil_probe.evaluate(test_ds.silence_features, test_ds.labels)
        if mode == "synthetic":
            dev_norm, test_norm, _ = generate_synthetic_benchmark(seed=config.seed, silence_normalized=True)
            sil_norm = LeadingSilenceBaseline(seed=config.seed).fit(dev_norm.silence_features, dev_norm.labels)
            silence_after = sil_norm.evaluate(test_norm.silence_features, test_norm.labels)

    results: dict[str, Any] = {
        "mode": mode,
        "dev_size": int(len(dev_ds.labels)),
        "test_size": int(len(test_ds.labels)),
        "overlap_audit": overlap_report.to_dict(),
        "quality_shortcut_audit": quality_audit,
        "leading_silence_control": {
            "before_normalization": silence_before,
            "after_normalization": silence_after,
        },
        "bootstrap_ci_quality_aware_vs_no_quality": bootstrap_ci,
        "comparator_metrics": comparator_rows,
        "coverage_deferral_metrics": coverage_rows,
        "degradation_metrics": degradation_rows,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        pd.DataFrame(comparator_rows).to_csv(out_path / "comparator_metrics.csv", index=False)
        pd.DataFrame(coverage_rows).to_csv(out_path / "coverage_deferral_metrics.csv", index=False)
        pd.DataFrame(degradation_rows).to_csv(out_path / "degradation_table.csv", index=False)

    return results
