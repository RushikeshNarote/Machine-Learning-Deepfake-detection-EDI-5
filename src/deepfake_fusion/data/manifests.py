"""Dataset manifest schemas, stream-label summaries, and group-disjoint splitting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

ModalityType = Literal["image", "speech", "video"]
REQUIRED_COMMON_COLS = {"sample_id", "path", "label"}


@dataclass(frozen=True)
class ManifestSample:
    """Normalized record representing a dataset sample across benchmarks."""

    sample_id: str
    path: str
    label: int
    modality: str
    manipulation_type: str = "unknown"
    dataset: str = "unknown"
    split: str = "test"
    audio_label: int | None = None
    visual_label: int | None = None
    group_id: str | None = None
    speaker_id: str | None = None
    source_clip_id: str | None = None
    generator: str | None = None
    audio_score: float | None = None
    visual_score: float | None = None
    audio_quality: float | None = None
    video_quality: float | None = None
    usable_audio: bool | None = None
    usable_video: bool | None = None

    def effective_group_id(self) -> str:
        """Return canonical grouping key so originals and derivatives stay in the same split."""
        return self.source_clip_id or self.group_id or self.sample_id


def _opt_str(val: object) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s if s and s.lower() != "nan" else None


def _opt_int(val: object) -> int | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    return int(val)


def _opt_float(val: object) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    return float(val)


def _opt_bool(val: object) -> bool | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes"}


def _infer_stream_labels(label: int, manip: str, audio_label: int | None, visual_label: int | None) -> tuple[int | None, int | None]:
    if audio_label is not None or visual_label is not None:
        return audio_label, visual_label
    m = manip.lower()
    if m == "real" or label == 0:
        return 0, 0
    if m == "audio_only":
        return 1, 0
    if m == "visual_only":
        return 0, 1
    if m == "dual_stream":
        return 1, 1
    return None, None


def load_manifest(path: str | Path, default_modality: ModalityType = "video") -> list[ManifestSample]:
    """Load a CSV or JSONL manifest into normalized ManifestSample records."""
    file_path = Path(path)
    if file_path.suffix.lower() == ".jsonl":
        df = pd.read_json(file_path, lines=True)
    elif file_path.suffix.lower() == ".json":
        df = pd.read_json(file_path)
    else:
        df = pd.read_csv(file_path)

    missing = REQUIRED_COMMON_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {file_path} missing required columns: {sorted(missing)}")

    records: list[ManifestSample] = []
    for row in df.to_dict(orient="records"):
        label = int(row["label"])
        modality = str(row.get("modality", default_modality))
        manip = _opt_str(row.get("manipulation_type"))
        if manip is None:
            manip = "real" if label == 0 else f"{modality}_fake"
        a_lbl, v_lbl = _opt_int(row.get("audio_label")), _opt_int(row.get("visual_label"))
        if modality == "video":
            a_lbl, v_lbl = _infer_stream_labels(label, manip, a_lbl, v_lbl)

        records.append(
            ManifestSample(
                sample_id=str(row["sample_id"]),
                path=str(row["path"]),
                label=label,
                modality=modality,
                manipulation_type=manip,
                dataset=str(row.get("dataset", "unknown")),
                split=str(row.get("split", "test")),
                audio_label=a_lbl,
                visual_label=v_lbl,
                group_id=_opt_str(row.get("group_id")),
                speaker_id=_opt_str(row.get("speaker_id")),
                source_clip_id=_opt_str(row.get("source_clip_id")),
                generator=_opt_str(row.get("generator")),
                audio_score=_opt_float(row.get("audio_score")),
                visual_score=_opt_float(row.get("visual_score")),
                audio_quality=_opt_float(row.get("audio_quality")),
                video_quality=_opt_float(row.get("video_quality")),
                usable_audio=_opt_bool(row.get("usable_audio")),
                usable_video=_opt_bool(row.get("usable_video")),
            )
        )
    return records


def save_manifest(samples: list[ManifestSample], path: str | Path) -> Path:
    """Persist ManifestSample records to CSV or JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([s.__dict__ for s in samples])
    if out_path.suffix.lower() == ".jsonl":
        df.to_json(out_path, orient="records", lines=True)
    else:
        df.to_csv(out_path, index=False)
    return out_path


def resolve_sample_path(sample: ManifestSample, root_dir: str | Path | None = None) -> Path:
    """Resolve sample relative path against an optional dataset root directory."""
    p = Path(sample.path)
    if p.is_absolute() or root_dir is None:
        return p
    return Path(root_dir) / p


def summarize_paired_stream_counts(samples: list[ManifestSample]) -> dict[str, int]:
    """Count the four paired audio-video manipulation quadrants."""
    counts = {
        "total": len(samples),
        "real_audio_real_video": 0,
        "fake_audio_real_video": 0,
        "real_audio_fake_video": 0,
        "fake_audio_fake_video": 0,
        "unlabeled_stream": 0,
    }
    for s in samples:
        if s.audio_label is None or s.visual_label is None:
            counts["unlabeled_stream"] += 1
        elif s.audio_label == 0 and s.visual_label == 0:
            counts["real_audio_real_video"] += 1
        elif s.audio_label == 1 and s.visual_label == 0:
            counts["fake_audio_real_video"] += 1
        elif s.audio_label == 0 and s.visual_label == 1:
            counts["real_audio_fake_video"] += 1
        else:
            counts["fake_audio_fake_video"] += 1
    return counts


def group_split_manifest(
    samples: list[ManifestSample],
    split_ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> list[ManifestSample]:
    """Assign splits grouped by source clip / group_id (stratified by label) so derivatives never cross splits."""
    ratios = split_ratios or {"train": 0.5, "val": 0.2, "fusion_cal": 0.15, "test": 0.15}
    names = list(ratios.keys())
    probs = np.array([ratios[k] for k in names], dtype=np.float64)
    probs = probs / probs.sum()

    grouped: dict[str, list[ManifestSample]] = defaultdict(list)
    for s in samples:
        grouped[s.effective_group_id()].append(s)

    # Stratify groups by majority label so every split receives both positive and negative groups when possible
    by_label: dict[int, list[str]] = defaultdict(list)
    for gkey, items in sorted(grouped.items()):
        maj = int(round(float(np.mean([x.label for x in items]))))
        by_label[maj].append(gkey)

    rng = np.random.default_rng(seed)
    split_buckets: dict[str, list[str]] = {name: [] for name in names}
    for _, gkeys in sorted(by_label.items()):
        rng.shuffle(gkeys)
        n_g = len(gkeys)
        raw = probs * n_g
        counts = np.floor(raw).astype(int)
        rem = n_g - int(counts.sum())
        if rem > 0:
            order = np.argsort(-(raw - counts), kind="stable")
            for idx in order[:rem]:
                counts[int(idx)] += 1
        cursor = 0
        for split_name, cnt in zip(names, counts):
            split_buckets[split_name].extend(gkeys[cursor : cursor + int(cnt)])
            cursor += int(cnt)

    assigned: list[ManifestSample] = []
    for split_name in names:
        for gkey in split_buckets[split_name]:
            for item in grouped[gkey]:
                assigned.append(replace(item, split=split_name))
    return assigned


def audit_split_group_leakage(samples: list[ManifestSample]) -> dict[str, object]:
    """Check whether any group_id / source_clip_id appears in more than one split."""
    group_to_splits: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        group_to_splits[s.effective_group_id()].add(s.split)
    leaking = {g: sorted(sp) for g, sp in group_to_splits.items() if len(sp) > 1}
    return {
        "total_groups": len(group_to_splits),
        "leaking_groups_count": len(leaking),
        "leaking_groups": leaking,
        "passed": len(leaking) == 0,
    }
