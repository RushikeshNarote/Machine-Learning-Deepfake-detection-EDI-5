"""Unified inference pipeline across standalone image, standalone speech, and audio-visual video."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from deepfake_fusion.config import ProjectConfig, load_config
from deepfake_fusion.data.preprocessing import (
    compute_log_mel_spectrogram,
    extract_face_track,
    load_audio_waveform,
    load_image_tensor,
    pad_or_crop_waveform,
)
from deepfake_fusion.evaluation.benchmark import generate_synthetic_benchmark
from deepfake_fusion.explainability.heatmaps import (
    compute_spatial_saliency_overlay,
    plot_av_timeline,
    plot_spectrogram,
)
from deepfake_fusion.explainability.pdf_report import generate_forensic_pdf_report
from deepfake_fusion.fusion.av_fusion import QualityAwareFusionSuite
from deepfake_fusion.fusion.calibration import StandaloneBranchState
from deepfake_fusion.models.image import FrozenCLIPProbeDetector, ResNet50ImageDetector
from deepfake_fusion.models.speech import AASISTSpeechDetector, LogMelCNNDetector
from deepfake_fusion.models.video import EfficientNetGRUDetector
from deepfake_fusion.quality.audio_quality import estimate_audio_quality
from deepfake_fusion.quality.video_quality import estimate_video_quality


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_path(raw_path: str | Path) -> Path:
    p = Path(raw_path)
    if p.exists() or p.is_absolute():
        return p
    alt = _REPO_ROOT / p
    return alt if alt.exists() else p


class DeepfakeAnalysisPipeline:
    """End-to-end detector orchestrating modality models, quality estimation, fusion, and reporting."""

    def __init__(
        self,
        config: ProjectConfig | None = None,
        pretrained_backbones: bool = False,
        artifact_dir: str | Path = "artifacts/reports",
        use_trained_checkpoints: bool | None = None,
    ) -> None:
        self.config = config or load_config()
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.image_resnet = ResNet50ImageDetector(pretrained=pretrained_backbones).to(self.device).eval()
        self.image_clip = FrozenCLIPProbeDetector(
            model_name=self.config.image.clip_model_name,
            use_pretrained_clip=pretrained_backbones,
        ).to(self.device).eval()
        self.speech_cnn = LogMelCNNDetector().to(self.device).eval()
        self.speech_aasist = AASISTSpeechDetector(sample_rate=self.config.speech.sample_rate).to(self.device).eval()
        self.video_model = EfficientNetGRUDetector(
            pretrained=pretrained_backbones,
            gru_hidden_dim=self.config.video.gru_hidden_dim,
        ).to(self.device).eval()

        load_ckpts = (
            self.config.prototype.use_trained_checkpoints
            if use_trained_checkpoints is None
            else use_trained_checkpoints
        )
        ckpt_dir = _resolve_project_path(self.config.prototype.checkpoint_dir)
        fusion_state_path = _resolve_project_path(self.config.prototype.fusion_state_path)

        self.loaded_checkpoints: dict[str, str] = {
            "image_resnet50": "untrained_demo_only",
            "image_clip_probe": "untrained_demo_only",
            "speech_logmel_cnn": "untrained_demo_only",
            "speech_aasist": "untrained_demo_only",
            "video_efficientnet_gru": "untrained_demo_only",
            "fusion_state": "synthetic_fallback",
            "standalone_speech_model": "unavailable_missing_checkpoint",
            "standalone_speech_state": "unavailable_missing_checkpoint",
            "standalone_image_model": "unavailable_missing_checkpoint",
            "standalone_image_state": "unavailable_missing_checkpoint",
        }
        self.standalone_speech_state: StandaloneBranchState | None = None
        self.standalone_speech_model: torch.nn.Module | None = None
        self.standalone_image_state: StandaloneBranchState | None = None
        self.standalone_image_model: torch.nn.Module | None = None

        if load_ckpts:
            cnn_ckpt = ckpt_dir / "logmel_cnn.pt"
            aasist_ckpt = ckpt_dir / "aasist.pt"
            gru_ckpt = ckpt_dir / "efficientnet_gru.pt"
            if cnn_ckpt.exists():
                self.speech_cnn.load_state_dict(torch.load(cnn_ckpt, map_location=self.device, weights_only=True))
                self.loaded_checkpoints["speech_logmel_cnn"] = str(cnn_ckpt)
            if aasist_ckpt.exists():
                self.speech_aasist.load_state_dict(torch.load(aasist_ckpt, map_location=self.device, weights_only=True))
                self.loaded_checkpoints["speech_aasist"] = str(aasist_ckpt)
            if gru_ckpt.exists():
                self.video_model.load_state_dict(torch.load(gru_ckpt, map_location=self.device, weights_only=True))
                self.loaded_checkpoints["video_efficientnet_gru"] = str(gru_ckpt)

            sp_state_path = _resolve_project_path(self.config.prototype.standalone_speech_state_path)
            sp_ckpt_dir = _resolve_project_path(self.config.prototype.standalone_speech_checkpoint_dir)
            if sp_state_path.exists():
                sp_state = StandaloneBranchState.load(sp_state_path)
                sp_ckpt = sp_ckpt_dir / f"{sp_state.selected_model}.pt"
                if not sp_ckpt.exists():
                    sp_ckpt = _resolve_project_path(sp_state.checkpoint_path)
                if sp_ckpt.exists():
                    if sp_state.selected_model == "logmel_cnn":
                        sp_model: torch.nn.Module = LogMelCNNDetector().to(self.device).eval()
                    else:
                        sp_model = AASISTSpeechDetector(sample_rate=self.config.speech.sample_rate).to(self.device).eval()
                    sp_model.load_state_dict(torch.load(sp_ckpt, map_location=self.device, weights_only=True))
                    self.standalone_speech_state = sp_state
                    self.standalone_speech_model = sp_model
                    self.loaded_checkpoints["standalone_speech_state"] = str(sp_state_path)
                    self.loaded_checkpoints["standalone_speech_model"] = f"{sp_state.selected_model}:{sp_ckpt}"

            im_state_path = _resolve_project_path(self.config.prototype.standalone_image_state_path)
            im_ckpt_dir = _resolve_project_path(self.config.prototype.standalone_image_checkpoint_dir)
            if im_state_path.exists():
                im_state = StandaloneBranchState.load(im_state_path)
                im_ckpt = im_ckpt_dir / f"{im_state.selected_model}.pt"
                if not im_ckpt.exists():
                    im_ckpt = _resolve_project_path(im_state.checkpoint_path)
                if im_ckpt.exists():
                    im_sd = torch.load(im_ckpt, map_location=self.device, weights_only=True)
                    if im_state.selected_model == "clip_probe":
                        uses_hf_clip = any(k.startswith("vision_encoder.vision_model.") for k in im_sd)
                        im_model: torch.nn.Module = FrozenCLIPProbeDetector(
                            model_name=self.config.image.clip_model_name,
                            use_pretrained_clip=uses_hf_clip,
                        ).to(self.device).eval()
                    else:
                        im_model = ResNet50ImageDetector(pretrained=False).to(self.device).eval()
                    im_model.load_state_dict(im_sd)
                    self.standalone_image_state = im_state
                    self.standalone_image_model = im_model
                    self.loaded_checkpoints["standalone_image_state"] = str(im_state_path)
                    self.loaded_checkpoints["standalone_image_model"] = f"{im_state.selected_model}:{im_ckpt}"
                    if im_state.selected_model == "clip_probe":
                        self.loaded_checkpoints["image_clip_probe"] = str(im_ckpt)
                    else:
                        self.loaded_checkpoints["image_resnet50"] = str(im_ckpt)

        if load_ckpts and fusion_state_path.exists():
            self.fusion_suite = QualityAwareFusionSuite.load_state(fusion_state_path)
            self.fusion_suite.default_comparator = self.config.fusion.default_comparator
            self.loaded_checkpoints["fusion_state"] = str(fusion_state_path)
        else:
            dev_ds, _, _ = generate_synthetic_benchmark(n_dev=400, n_test=100, seed=self.config.seed)
            self.fusion_suite = QualityAwareFusionSuite(
                seed=self.config.seed,
                default_comparator=self.config.fusion.default_comparator,
            ).fit(
                p_a_dev=dev_ds.p_a,
                p_v_dev=dev_ds.p_v,
                q_a_dev=dev_ds.q_a,
                q_v_dev=dev_ds.q_v,
                labels_dev=dev_ds.labels,
                target_fpr=self.config.fusion.target_fpr,
                missing_stream_strong_fpr=self.config.fusion.missing_stream_strong_fpr,
            )

        if self.config.quality.min_audio_quality_for_clear is not None:
            self.fusion_suite.min_audio_quality_for_clear = float(self.config.quality.min_audio_quality_for_clear)
        if self.config.quality.min_video_quality_for_clear is not None:
            self.fusion_suite.min_video_quality_for_clear = float(self.config.quality.min_video_quality_for_clear)

    @staticmethod
    def _build_evidence_context(
        modality: str,
        state: StandaloneBranchState | None = None,
    ) -> tuple[str, str]:
        """Build separated dataset benchmark summary and authenticity-disclaimer caveat."""
        if modality == "image" and state is not None:
            scope = state.benchmark_scope
            if "SD15" in scope or "Midjourney" in scope:
                status = (
                    f"{scope} | Fully AI-generated only; unseen-generator drop: "
                    "SD15 AUROC=0.9178 (recall=0.7440) -> Midjourney AUROC=0.7273 (recall=0.3120)"
                )
            else:
                status = f"{scope} | Scoped strictly to fully AI-generated images vs. photographs"
            caveat = (
                "Individual-file scores are separate from dataset benchmark metrics and are NOT proof of authenticity. "
                "Scoped strictly to fully AI-generated images (not localized edits); carries pretraining overlap risk "
                "(ImageNet / web scale), and recall fell sharply on held-out Midjourney (0.7440 -> 0.3120; AUROC 0.9178 -> 0.7273)."
            )
            return status, caveat
        if modality == "speech" and state is not None:
            scope = state.benchmark_scope
            if "In-the-Wild" in scope:
                status = (
                    f"{scope} | WARNING — Failed zero-shot In-the-Wild transfer "
                    "(n=31,779: AUROC=0.4888, EER=0.4984, 89.64% FPR at frozen studio threshold)"
                )
            else:
                status = scope
            caveat = (
                "PROMINENT TRANSFER FAILURE: Frozen ASVspoof 2019 LA AASIST (dev EER=0.0599, LA eval EER=0.2464) "
                "collapsed on unconstrained In-the-Wild speech (n=31,779: AUROC=0.4888, EER=0.4984, 89.64% FPR on real audio). "
                "Individual-file scores are separate from dataset benchmarks and are NOT proof of authenticity."
            )
            return status, caveat
        status = (
            "Within-dataset LAV-DF evaluated (max_fusion + quality gate; n=1,200 disjoint holdout; "
            "speaker overlap unverifiable; cross-dataset FakeAVCeleb<->LAV-DF untested)"
        )
        caveat = (
            "Within-dataset LAV-DF evaluation only (cross-dataset FakeAVCeleb<->LAV-DF untested; speaker IDs absent in LAV-DF metadata). "
            "Degraded or single-stream inconclusive evidence triggers 'Needs review'. Individual-file scores are separate from dataset benchmarks "
            "and NEVER constitute proof of authenticity."
        )
        return status, caveat

    def _run_speech_models(self, waveform: np.ndarray) -> tuple[float, float, np.ndarray]:
        target_len = int(self.config.speech.sample_rate * self.config.speech.duration_sec)
        fixed_wav = pad_or_crop_waveform(waveform, target_len)
        log_mel = compute_log_mel_spectrogram(
            fixed_wav,
            sample_rate=self.config.speech.sample_rate,
            n_mels=self.config.speech.n_mels,
            n_fft=self.config.speech.n_fft,
            hop_length=self.config.speech.hop_length,
            win_length=self.config.speech.win_length,
        )
        with torch.no_grad():
            mel_t = torch.from_numpy(log_mel).unsqueeze(0).unsqueeze(0).to(self.device)
            cnn_prob = float(torch.sigmoid(self.speech_cnn(mel_t)).item())
            wav_t = torch.from_numpy(fixed_wav).unsqueeze(0).to(self.device)
            aasist_prob = float(torch.sigmoid(self.speech_aasist(wav_t)).item())
        return cnn_prob, aasist_prob, log_mel

    def analyze_image(self, image_path: str | Path, report_id: str | None = None) -> dict[str, Any]:
        """Run trained standalone image detector, or suppress scores cleanly if checkpoint is missing."""
        rid = report_id or uuid.uuid4().hex[:10]
        tensor, rgb = load_image_tensor(image_path, size=self.config.image.input_size)
        tensor = tensor.to(self.device)
        heatmap_path = self.artifact_dir / f"{rid}_heatmap.png"

        if self.standalone_image_state is None or self.standalone_image_model is None:
            compute_spatial_saliency_overlay(self.image_resnet, tensor, rgb, output_path=heatmap_path)
            result: dict[str, Any] = {
                "report_id": rid,
                "modality": "image",
                "demo_only": True,
                "benchmark_status": (
                    "UNAVAILABLE / DEMO-ONLY (standalone image benchmark unrun; GenImage checkpoint missing — "
                    "untrained scores suppressed)"
                ),
                "outcome": "needs_review",
                "outcome_label": "Unavailable / Demo-only — Needs review",
                "fused_score": None,
                "uncertainty": 1.0,
                "analyzed_streams": "image_only",
                "streams_unavailable": ["audio"],
                "fusion_method": "unavailable_untrained_suppressed",
                "loaded_checkpoints": {
                    "standalone_image_model": self.loaded_checkpoints["standalone_image_model"],
                    "standalone_image_state": self.loaded_checkpoints["standalone_image_state"],
                },
                "resnet50_score": None,
                "clip_probe_score": None,
                "audio_score": None,
                "visual_score": None,
                "audio_quality": None,
                "video_quality": None,
                "usable_audio": False,
                "usable_video": True,
                "rationale": (
                    "No trained standalone image checkpoint is available (GenImage benchmark pending). "
                    "Untrained head probabilities are suppressed rather than reported as detection results."
                ),
                "heatmap_path": str(heatmap_path),
                "timeline_path": None,
            }
            pdf_path = self.artifact_dir / f"{rid}_report.pdf"
            generate_forensic_pdf_report(result, pdf_path, heatmap_path=heatmap_path)
            result["pdf_path"] = str(pdf_path)
            return result

        state = self.standalone_image_state
        bench_status, evidence_caveat = self._build_evidence_context("image", state)
        with torch.no_grad():
            raw_prob = float(torch.sigmoid(self.standalone_image_model(tensor)).item())
        cal_prob = state.calibrate_score(raw_prob)
        unc = float(1.0 - min(1.0, abs(cal_prob - state.tau_pos) * 2.0))
        if cal_prob >= state.tau_pos:
            outcome = "suspected_manipulation"
            rationale = (
                f"Trained standalone {state.selected_model} calibrated score ({cal_prob:.4f} >= tau_pos={state.tau_pos:.4f}) "
                "exceeded frozen GenImage threshold (statistical model score; see unseen-generator limitations)."
            )
        elif cal_prob <= state.tau_neg:
            outcome = "no_manipulation_detected"
            rationale = (
                f"Trained standalone {state.selected_model} calibrated score ({cal_prob:.4f} <= tau_neg={state.tau_neg:.4f}) "
                "fell below the clear cutoff, so no manipulation was detected in this image; this is NOT proof of authenticity "
                "(scoped to fully generated images; unseen Midjourney recall dropped to 0.3120)."
            )
        else:
            outcome = "needs_review"
            rationale = (
                f"Calibrated standalone {state.selected_model} score ({cal_prob:.4f}) lies in review band "
                f"({state.tau_neg:.4f}, {state.tau_pos:.4f})."
            )

        compute_spatial_saliency_overlay(self.standalone_image_model, tensor, rgb, output_path=heatmap_path)
        result = {
            "report_id": rid,
            "modality": "image",
            "demo_only": False,
            "benchmark_status": bench_status,
            "evidence_caveat": evidence_caveat,
            "eval_exposure_audit": state.eval_exposure_audit,
            "outcome": outcome,
            "fused_score": cal_prob,
            "uncertainty": unc,
            "analyzed_streams": "image_only",
            "streams_unavailable": ["audio"],
            "fusion_method": f"standalone_{state.selected_model}_calibrated",
            "decision_thresholds": {"tau_pos": state.tau_pos, "tau_neg": state.tau_neg},
            "loaded_checkpoints": {
                "standalone_image_model": self.loaded_checkpoints["standalone_image_model"],
                "standalone_image_state": self.loaded_checkpoints["standalone_image_state"],
            },
            "resnet50_score": cal_prob if state.selected_model == "resnet50" else None,
            "clip_probe_score": cal_prob if state.selected_model == "clip_probe" else None,
            "audio_score": None,
            "visual_score": cal_prob,
            "audio_quality": None,
            "video_quality": None,
            "usable_audio": False,
            "usable_video": True,
            "rationale": rationale,
            "heatmap_path": str(heatmap_path),
            "timeline_path": None,
        }
        pdf_path = self.artifact_dir / f"{rid}_report.pdf"
        generate_forensic_pdf_report(result, pdf_path, heatmap_path=heatmap_path)
        result["pdf_path"] = str(pdf_path)
        return result

    def analyze_speech(self, audio_path: str | Path, report_id: str | None = None) -> dict[str, Any]:
        """Run trained standalone speech detector, or suppress scores cleanly if checkpoint is missing."""
        rid = report_id or uuid.uuid4().hex[:10]
        wav, sr, has_audio = load_audio_waveform(
            audio_path,
            target_sr=self.config.speech.sample_rate,
            max_duration_sec=self.config.speech.duration_sec,
        )
        aq = estimate_audio_quality(
            wav,
            sample_rate=sr,
            has_audio=has_audio,
            min_vad_ratio=self.config.quality.min_vad_ratio,
            min_audio_sec=self.config.quality.min_audio_sec,
        )

        target_len = int(self.config.speech.sample_rate * self.config.speech.duration_sec)
        fixed_wav = pad_or_crop_waveform(wav, target_len)
        log_mel = compute_log_mel_spectrogram(
            fixed_wav,
            sample_rate=self.config.speech.sample_rate,
            n_mels=self.config.speech.n_mels,
            n_fft=self.config.speech.n_fft,
            hop_length=self.config.speech.hop_length,
            win_length=self.config.speech.win_length,
        )
        spec_path: Path | None = None
        if aq.usable_audio:
            spec_path = self.artifact_dir / f"{rid}_spectrogram.png"
            plot_spectrogram(log_mel, spec_path)

        if self.standalone_speech_state is None or self.standalone_speech_model is None:
            result: dict[str, Any] = {
                "report_id": rid,
                "modality": "speech",
                "demo_only": True,
                "benchmark_status": (
                    "UNAVAILABLE / DEMO-ONLY (standalone speech benchmark unrun; ASVspoof 2019 LA / "
                    "In-the-Wild checkpoint missing — untrained/cross-domain scores suppressed)"
                ),
                "outcome": "needs_review",
                "outcome_label": "Unavailable / Demo-only — Needs review",
                "fused_score": None,
                "uncertainty": 1.0,
                "analyzed_streams": "audio_only" if aq.usable_audio else "none",
                "streams_unavailable": ["visual"] if aq.usable_audio else ["audio", "visual"],
                "fusion_method": "unavailable_untrained_suppressed",
                "loaded_checkpoints": {
                    "standalone_speech_model": self.loaded_checkpoints["standalone_speech_model"],
                    "standalone_speech_state": self.loaded_checkpoints["standalone_speech_state"],
                },
                "logmel_cnn_score": None,
                "aasist_score": None,
                "audio_score": None,
                "visual_score": None,
                "audio_quality": aq.quality_score,
                "audio_quality_details": aq.to_dict(),
                "video_quality": None,
                "usable_audio": bool(aq.usable_audio),
                "usable_video": False,
                "rationale": (
                    "No trained standalone speech checkpoint found (ASVspoof 2019 LA / In-the-Wild benchmark pending). "
                    "Untrained and cross-domain LAV-DF scores are suppressed rather than reported as standalone results."
                ),
                "heatmap_path": str(spec_path) if spec_path else None,
                "timeline_path": None,
            }
            pdf_path = self.artifact_dir / f"{rid}_report.pdf"
            generate_forensic_pdf_report(result, pdf_path, heatmap_path=spec_path)
            result["pdf_path"] = str(pdf_path)
            return result

        state = self.standalone_speech_state
        bench_status, evidence_caveat = self._build_evidence_context("speech", state)
        if not aq.usable_audio:
            result = {
                "report_id": rid,
                "modality": "speech",
                "demo_only": False,
                "benchmark_status": bench_status,
                "evidence_caveat": evidence_caveat,
                "outcome": "needs_review",
                "fused_score": None,
                "uncertainty": 1.0,
                "analyzed_streams": "none",
                "streams_unavailable": ["audio", "visual"],
                "fusion_method": f"standalone_{state.selected_model}_calibrated",
                "loaded_checkpoints": {
                    "standalone_speech_model": self.loaded_checkpoints["standalone_speech_model"],
                    "standalone_speech_state": self.loaded_checkpoints["standalone_speech_state"],
                },
                "audio_score": None,
                "visual_score": None,
                "audio_quality": aq.quality_score,
                "audio_quality_details": aq.to_dict(),
                "video_quality": None,
                "usable_audio": False,
                "usable_video": False,
                "rationale": f"Speech sample failed usability gate ({aq.reason}); deferred for review.",
                "heatmap_path": None,
                "timeline_path": None,
            }
            pdf_path = self.artifact_dir / f"{rid}_report.pdf"
            generate_forensic_pdf_report(result, pdf_path)
            result["pdf_path"] = str(pdf_path)
            return result

        with torch.no_grad():
            if state.selected_model == "logmel_cnn":
                x_in = torch.from_numpy(log_mel).unsqueeze(0).unsqueeze(0).to(self.device)
            else:
                x_in = torch.from_numpy(fixed_wav).unsqueeze(0).to(self.device)
            raw_prob = float(torch.sigmoid(self.standalone_speech_model(x_in)).item())
        pa_cal = state.calibrate_score(raw_prob)
        qa_floor = state.min_quality_for_clear
        if pa_cal >= state.tau_pos and aq.quality_score >= qa_floor:
            outcome = "suspected_manipulation"
            unc = 0.2
            rationale = (
                f"Trained standalone {state.selected_model} exceeded frozen ASVspoof LA threshold "
                f"(calibrated={pa_cal:.4f} >= {state.tau_pos:.4f}); caution: studio-trained AASIST exhibited 89.64% FPR on wild speech."
            )
        elif pa_cal <= state.tau_neg and aq.quality_score >= qa_floor:
            outcome = "no_manipulation_detected"
            unc = 0.25
            rationale = (
                f"No manipulation detected by ASVspoof-trained {state.selected_model} "
                f"(calibrated={pa_cal:.4f} <= {state.tau_neg:.4f}); this is NOT proof of authenticity and failed In-the-Wild transfer "
                "(AUROC=0.4888, EER=0.4984)."
            )
        else:
            outcome = "needs_review"
            unc = 0.75
            rationale = (
                f"Deferred for review: borderline calibrated speech score ({pa_cal:.4f}) or "
                f"audio quality ({aq.quality_score:.3f} vs {qa_floor:.2f})."
            )

        result = {
            "report_id": rid,
            "modality": "speech",
            "demo_only": False,
            "benchmark_status": bench_status,
            "evidence_caveat": evidence_caveat,
            "eval_exposure_audit": state.eval_exposure_audit,
            "outcome": outcome,
            "fused_score": pa_cal,
            "uncertainty": unc,
            "analyzed_streams": "audio_only",
            "streams_unavailable": ["visual"],
            "fusion_method": f"standalone_{state.selected_model}_calibrated",
            "decision_thresholds": {
                "tau_pos": state.tau_pos,
                "tau_neg": state.tau_neg,
                "min_audio_quality_for_clear": qa_floor,
            },
            "loaded_checkpoints": {
                "standalone_speech_model": self.loaded_checkpoints["standalone_speech_model"],
                "standalone_speech_state": self.loaded_checkpoints["standalone_speech_state"],
            },
            "logmel_cnn_score": pa_cal if state.selected_model == "logmel_cnn" else None,
            "aasist_score": pa_cal if state.selected_model == "aasist" else None,
            "audio_score": pa_cal,
            "visual_score": None,
            "audio_quality": aq.quality_score,
            "audio_quality_details": aq.to_dict(),
            "video_quality": None,
            "usable_audio": True,
            "usable_video": False,
            "rationale": rationale,
            "heatmap_path": str(spec_path) if spec_path else None,
            "timeline_path": None,
        }
        pdf_path = self.artifact_dir / f"{rid}_report.pdf"
        generate_forensic_pdf_report(result, pdf_path, heatmap_path=spec_path)
        result["pdf_path"] = str(pdf_path)
        return result

    def analyze_video(self, video_path: str | Path, report_id: str | None = None) -> dict[str, Any]:
        """Run audio-visual video inference using loaded LAV-DF checkpoints and frozen max_fusion policy."""
        rid = report_id or uuid.uuid4().hex[:10]
        face_track = extract_face_track(
            video_path,
            num_frames=self.config.video.num_frames,
            face_size=self.config.video.face_size,
        )
        vq = estimate_video_quality(face_track, min_face_ratio=self.config.quality.min_face_ratio)

        wav, sr, has_audio = load_audio_waveform(
            video_path,
            target_sr=self.config.speech.sample_rate,
            max_duration_sec=self.config.speech.duration_sec,
        )
        aq = estimate_audio_quality(
            wav,
            sample_rate=sr,
            has_audio=has_audio,
            min_vad_ratio=self.config.quality.min_vad_ratio,
            min_audio_sec=self.config.quality.min_audio_sec,
        )

        visual_prob: float | None = None
        frame_probs = [0.5] * len(face_track.raw_crops)
        heatmap_path: Path | None = None
        if vq.usable_video:
            crops = face_track.crops.unsqueeze(0).to(self.device)
            mask_t = torch.from_numpy(face_track.valid_mask).unsqueeze(0).to(self.device)
            with torch.no_grad():
                clip_logit, frame_logits = self.video_model.forward_with_frames(crops, valid_mask=mask_t)
                visual_prob = float(torch.sigmoid(clip_logit).item())
                frame_probs = torch.sigmoid(frame_logits).squeeze(0).cpu().numpy().tolist()

            peak_idx = int(np.argmax(frame_probs))
            heatmap_path = self.artifact_dir / f"{rid}_heatmap.png"
            compute_spatial_saliency_overlay(
                self.video_model,
                crops,
                face_track.raw_crops[peak_idx],
                output_path=heatmap_path,
            )

        audio_prob: float | None = None
        if aq.usable_audio:
            _, aasist_prob, _ = self._run_speech_models(wav)
            audio_prob = aasist_prob

        decision = self.fusion_suite.decide_clip(
            p_a=audio_prob,
            p_v=visual_prob,
            q_a=aq.quality_score,
            q_v=vq.quality_score,
            usable_audio=aq.usable_audio,
            usable_video=vq.usable_video,
            min_audio_quality_for_clear=self.fusion_suite.min_audio_quality_for_clear,
            min_video_quality_for_clear=self.fusion_suite.min_video_quality_for_clear,
        )

        unavailable = []
        if not aq.usable_audio:
            unavailable.append("audio")
        if not vq.usable_video:
            unavailable.append("visual")

        comp = self.fusion_suite.default_comparator
        timeline_path = self.artifact_dir / f"{rid}_timeline.png"
        plot_av_timeline(
            frame_probs=frame_probs,
            audio_score=decision.audio_score,
            audio_quality=aq.quality_score,
            video_quality=vq.quality_score,
            output_path=timeline_path,
        )

        video_status, video_caveat = self._build_evidence_context("video")
        result: dict[str, Any] = {
            "report_id": rid,
            "modality": "video",
            "demo_only": False,
            "benchmark_status": video_status,
            "evidence_caveat": video_caveat,
            **decision.to_dict(),
            "streams_unavailable": unavailable,
            "fusion_method": comp,
            "raw_audio_score": audio_prob,
            "raw_visual_score": visual_prob,
            "decision_thresholds": {
                "tau_pos": self.fusion_suite.thresholds.get(comp),
                "tau_neg": self.fusion_suite.clear_thresholds.get(comp),
                "strong_audio_threshold": self.fusion_suite.strong_audio_threshold,
                "strong_visual_threshold": self.fusion_suite.strong_visual_threshold,
                "min_audio_quality_for_clear": self.fusion_suite.min_audio_quality_for_clear,
                "min_video_quality_for_clear": self.fusion_suite.min_video_quality_for_clear,
            },
            "loaded_checkpoints": self.loaded_checkpoints,
            "audio_quality_details": aq.to_dict(),
            "video_quality_details": vq.to_dict(),
            "frame_probs": frame_probs,
            "heatmap_path": str(heatmap_path) if heatmap_path else None,
            "timeline_path": str(timeline_path),
        }
        pdf_path = self.artifact_dir / f"{rid}_report.pdf"
        generate_forensic_pdf_report(
            result,
            pdf_path,
            heatmap_path=heatmap_path,
            timeline_path=timeline_path,
        )
        result["pdf_path"] = str(pdf_path)
        return result
