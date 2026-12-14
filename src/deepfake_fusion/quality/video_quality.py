"""Face-track visual quality estimation for quality-aware fusion and gating."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from deepfake_fusion.data.preprocessing import FaceTrackData


@dataclass(frozen=True)
class VideoQualityMetrics:
    """Interpretable visual face-track quality covariates and usability decision."""

    valid_face_ratio: float
    mean_det_confidence: float
    bbox_area_norm: float
    sharpness_norm: float
    quality_score: float
    usable_video: bool
    reason: str

    def to_feature_vector(self) -> np.ndarray:
        """Return 4D normalized quality vector in [0, 1]."""
        return np.array(
            [
                self.valid_face_ratio,
                self.mean_det_confidence,
                self.bbox_area_norm,
                self.sharpness_norm,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def estimate_video_quality(
    face_track: FaceTrackData,
    min_face_ratio: float = 0.25,
) -> VideoQualityMetrics:
    """Compute visual track quality from face detection consistency, size, and sharpness."""
    valid_mask = np.asarray(face_track.valid_mask, dtype=bool)
    if valid_mask.size == 0 or not np.any(valid_mask):
        return VideoQualityMetrics(
            valid_face_ratio=0.0,
            mean_det_confidence=0.0,
            bbox_area_norm=0.0,
            sharpness_norm=0.0,
            quality_score=0.0,
            usable_video=False,
            reason="no_face_detected",
        )

    valid_face_ratio = float(np.mean(valid_mask))
    mean_det_confidence = float(np.mean(face_track.confidences[valid_mask]))
    raw_area = float(np.mean(face_track.bbox_areas[valid_mask]))
    bbox_area_norm = float(np.clip(raw_area / 0.12, 0.0, 1.0))

    raw_sharpness = float(np.mean(face_track.sharpness_scores[valid_mask]))
    sharpness_norm = float(np.clip(raw_sharpness / 180.0, 0.0, 1.0))

    usable = bool(valid_face_ratio >= min_face_ratio)
    quality_score = float(
        np.clip(
            0.35 * valid_face_ratio
            + 0.25 * mean_det_confidence
            + 0.20 * bbox_area_norm
            + 0.20 * sharpness_norm,
            0.0,
            1.0,
        )
    )
    if not usable:
        quality_score = min(quality_score, 0.25)
        reason = "insufficient_valid_face_frames"
    else:
        reason = "ok"

    return VideoQualityMetrics(
        valid_face_ratio=valid_face_ratio,
        mean_det_confidence=mean_det_confidence,
        bbox_area_norm=bbox_area_norm,
        sharpness_norm=sharpness_norm,
        quality_score=quality_score,
        usable_video=usable,
        reason=reason,
    )
