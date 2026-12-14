"""User-facing CLI for inspecting an image, audio file, or video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from deepfake_fusion.config import load_config
from deepfake_fusion.pipeline import DeepfakeAnalysisPipeline

OUTCOME_DISPLAY = {
    "suspected_manipulation": "Suspected manipulation",
    "no_manipulation_detected": "No manipulation detected in analyzed evidence",
    "needs_review": "Needs review",
}


def format_cli_assessment(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize pipeline result to exact display labels, analyzed streams, and provenance."""
    outcome_key = str(raw["outcome"])
    available_scores: dict[str, float] = {}
    if raw.get("modality") == "image":
        if raw.get("resnet50_score") is not None:
            available_scores["image_resnet50"] = float(raw["resnet50_score"])
        if raw.get("clip_probe_score") is not None:
            available_scores["image_clip_probe"] = float(raw["clip_probe_score"])
    elif raw.get("modality") == "speech":
        if raw.get("usable_audio"):
            if raw.get("logmel_cnn_score") is not None:
                available_scores["speech_logmel_cnn"] = float(raw["logmel_cnn_score"])
            if raw.get("aasist_score") is not None:
                available_scores["speech_aasist"] = float(raw["aasist_score"])
            if raw.get("audio_score") is not None:
                available_scores["speech_calibrated"] = float(raw["audio_score"])
    else:
        if raw.get("usable_audio") and raw.get("audio_score") is not None:
            available_scores["audio_stream"] = float(raw["audio_score"])
        if raw.get("usable_video") and raw.get("visual_score") is not None:
            available_scores["visual_stream"] = float(raw["visual_score"])

    deferral_reason = raw["rationale"] if outcome_key == "needs_review" else None
    raw_fused = raw.get("fused_score")
    raw_unc = raw.get("uncertainty", 1.0)
    return {
        "assessment": raw.get("outcome_label") or OUTCOME_DISPLAY.get(outcome_key, "Needs review"),
        "modality": raw.get("modality"),
        "demo_only": bool(raw.get("demo_only", False)),
        "benchmark_status": raw.get("benchmark_status"),
        "evidence_caveat": raw.get("evidence_caveat"),
        "fusion_method": raw.get("fusion_method"),
        "analyzed_streams": raw.get("analyzed_streams"),
        "streams_unavailable": raw.get("streams_unavailable", []),
        "fused_score": None if raw_fused is None else round(float(raw_fused), 4),
        "uncertainty": round(float(raw_unc), 4),
        "available_stream_scores": available_scores,
        "audio_quality": raw.get("audio_quality"),
        "video_quality": raw.get("video_quality"),
        "decision_thresholds": raw.get("decision_thresholds"),
        "loaded_checkpoints": raw.get("loaded_checkpoints"),
        "deferral_reason": deferral_reason,
        "rationale": raw.get("rationale"),
        "pdf_report": raw.get("pdf_path"),
    }


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_config_path() -> str | None:
    for candidate in ("configs/prototype_lavdf.yaml", "configs/default.yaml"):
        p = Path(candidate)
        if p.exists():
            return str(p)
        alt = _REPO_ROOT / candidate
        if alt.exists():
            return str(alt)
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Analyze an image, speech file, or video for deepfake manipulation."
    )
    parser.add_argument("input_path", type=str, help="Path to input image, audio, or video file.")
    parser.add_argument(
        "--modality",
        choices=["auto", "image", "speech", "video"],
        default="auto",
        help="Input modality (auto-detected from extension by default).",
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config path.")
    parser.add_argument("--pretrained", action="store_true", help="Load pretrained vision weights.")
    parser.add_argument("--no-checkpoints", action="store_true", help="Skip loading trained checkpoints.")
    parser.add_argument("--artifact-dir", type=str, default="artifacts/reports", help="Output report folder.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    in_path = Path(args.input_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    modality = args.modality
    if modality == "auto":
        ext = in_path.suffix.lower()
        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            modality = "image"
        elif ext in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}:
            modality = "speech"
        else:
            modality = "video"

    cfg_path = args.config if args.config else _default_config_path()
    cfg = load_config(cfg_path)
    pipe = DeepfakeAnalysisPipeline(
        config=cfg,
        pretrained_backbones=args.pretrained,
        artifact_dir=args.artifact_dir,
        use_trained_checkpoints=not args.no_checkpoints,
    )
    if modality == "image":
        raw = pipe.analyze_image(in_path)
    elif modality == "speech":
        raw = pipe.analyze_speech(in_path)
    else:
        raw = pipe.analyze_video(in_path)

    formatted = format_cli_assessment(raw)
    if args.json:
        print(json.dumps(formatted, indent=2))
    else:
        print(f"Assessment       : {formatted['assessment']}")
        print(f"Status           : {formatted['benchmark_status']}")
        print(f"Modality         : {formatted['modality']} (analyzed={formatted['analyzed_streams']}, unavailable={formatted['streams_unavailable']})")
        score_str = "N/A (untrained/suppressed)" if formatted["fused_score"] is None else f"{formatted['fused_score']:.4f}"
        print(f"Fusion / Score   : {formatted['fusion_method']} -> {score_str} (uncertainty={formatted['uncertainty']:.4f})")
        print(f"Stream Scores    : {formatted['available_stream_scores'] or 'None (suppressed or unavailable)'}")
        print(f"Stream Quality   : audio={formatted['audio_quality']}, video={formatted['video_quality']}")
        if formatted["deferral_reason"]:
            print(f"Deferral Reason  : {formatted['deferral_reason']}")
        print(f"PDF Report       : {formatted['pdf_report']}")


if __name__ == "__main__":
    main()
