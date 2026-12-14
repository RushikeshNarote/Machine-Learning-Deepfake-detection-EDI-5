"""Preprocessing utilities for images, speech waveforms, log-mel spectrograms, and video face tracks."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import signal

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class FaceTrackData:
    """Extracted face crops and tracking metadata from a video clip."""

    crops: torch.Tensor  # (T, 3, H, W) normalized tensor
    raw_crops: list[np.ndarray]  # list of RGB uint8 face crops
    valid_mask: np.ndarray  # (T,) bool
    confidences: np.ndarray  # (T,) float32
    bbox_areas: np.ndarray  # (T,) float32 normalized by frame area
    sharpness_scores: np.ndarray  # (T,) float32 Laplacian variance


def load_image_tensor(image_path: str | Path | Image.Image, size: int = 224) -> tuple[torch.Tensor, np.ndarray]:
    """Load an RGB image and return normalized tensor (1, 3, H, W) and uint8 RGB array."""
    if isinstance(image_path, Image.Image):
        img = image_path.convert("RGB")
    else:
        img = Image.open(image_path).convert("RGB")
    resized = img.resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.uint8)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor, rgb


def _read_wav_pcm(wav_path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Read a WAV file using stdlib wave and resample with scipy if needed."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and len(data) > 0:
        num_out = max(1, int(round(len(data) * target_sr / sr)))
        data = signal.resample(data, num_out).astype(np.float32)
        sr = target_sr
    return data.astype(np.float32), sr


def _get_ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def load_audio_waveform(
    media_path: str | Path,
    target_sr: int = 16000,
    max_duration_sec: float | None = None,
) -> tuple[np.ndarray, int, bool]:
    """Load mono audio waveform from WAV, FLAC, or video via soundfile/ffmpeg. Returns (waveform, sr, has_audio)."""
    path = Path(media_path)
    suffix = path.suffix.lower()
    if suffix == ".wav":
        try:
            wav, sr = _read_wav_pcm(path, target_sr=target_sr)
            if max_duration_sec is not None:
                wav = wav[: int(target_sr * max_duration_sec)]
            return wav, sr, len(wav) > 0
        except Exception:
            pass

    if suffix in {".flac", ".ogg", ".wav", ".aiff"}:
        try:
            import soundfile as sf

            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if isinstance(data, np.ndarray) and data.ndim > 1:
                data = data.mean(axis=1)
            if max_duration_sec is not None and len(data) > 0:
                max_orig = int(sr * max_duration_sec) + max(1, int(sr * 0.05))
                data = data[:max_orig]
            if sr != target_sr and len(data) > 0:
                num_out = max(1, int(round(len(data) * target_sr / sr)))
                data = signal.resample(data, num_out).astype(np.float32)
                sr = target_sr
            if max_duration_sec is not None:
                data = data[: int(target_sr * max_duration_sec)]
            wav = np.asarray(data, dtype=np.float32)
            return wav, int(sr), len(wav) > 0
        except Exception:
            pass

    ffmpeg = _get_ffmpeg_exe()
    if ffmpeg is None:
        return np.zeros(0, dtype=np.float32), target_sr, False

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_wav = Path(tmpdir) / "audio.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "wav",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not tmp_wav.exists():
            return np.zeros(0, dtype=np.float32), target_sr, False
        wav, sr = _read_wav_pcm(tmp_wav, target_sr=target_sr)
        if max_duration_sec is not None:
            wav = wav[: int(target_sr * max_duration_sec)]
        return wav, sr, len(wav) > 0


def pad_or_crop_waveform(waveform: np.ndarray, target_length: int) -> np.ndarray:
    """Pad with zeros or center-crop a 1D waveform to target_length."""
    if len(waveform) == target_length:
        return waveform.astype(np.float32)
    if len(waveform) > target_length:
        start = (len(waveform) - target_length) // 2
        return waveform[start : start + target_length].astype(np.float32)
    padded = np.zeros(target_length, dtype=np.float32)
    padded[: len(waveform)] = waveform
    return padded


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=16)
def build_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float = 20.0, fmax: float | None = None) -> np.ndarray:
    """Create an (n_mels, n_fft // 2 + 1) triangular mel filterbank matrix."""
    fmax = fmax or (sample_rate / 2.0)
    mels = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, center):
                if 0 <= k < fb.shape[1]:
                    fb[m - 1, k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, right):
                if 0 <= k < fb.shape[1]:
                    fb[m - 1, k] = (right - k) / (right - center)
    return fb


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 80,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
) -> np.ndarray:
    """Compute log-mel spectrogram of shape (n_mels, T) without torchaudio/librosa."""
    if len(waveform) < win_length:
        waveform = pad_or_crop_waveform(waveform, win_length)
    _, _, zxx = signal.stft(
        waveform,
        fs=sample_rate,
        window="hann",
        nperseg=win_length,
        noverlap=win_length - hop_length,
        nfft=n_fft,
        boundary=None,
        padded=False,
    )
    power = np.abs(zxx) ** 2
    fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel = fb @ power
    log_mel = np.log(np.maximum(mel, 1e-8)).astype(np.float32)
    return log_mel


_MTCNN_INSTANCE = None


def _get_face_detector():
    """Lazily initialize MTCNN (GPU if available, else CPU) or OpenCV Haar cascade."""
    global _MTCNN_INSTANCE
    if _MTCNN_INSTANCE is not None:
        return ("mtcnn", _MTCNN_INSTANCE)
    try:
        from facenet_pytorch import MTCNN

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        _MTCNN_INSTANCE = MTCNN(keep_all=False, device=dev)
        return ("mtcnn", _MTCNN_INSTANCE)
    except Exception:
        pass
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        return ("haar", cascade)
    return ("none", None)


def _detect_faces_batch(
    frames_rgb: list[np.ndarray],
    detector: tuple[str, object],
) -> list[tuple[tuple[int, int, int, int] | None, float]]:
    """Detect primary face box and confidence for each frame in a clip."""
    kind, obj = detector
    if kind == "mtcnn" and obj is not None:
        try:
            boxes_batch, probs_batch = obj.detect(frames_rgb)
            results: list[tuple[tuple[int, int, int, int] | None, float]] = []
            for boxes, probs in zip(boxes_batch, probs_batch):
                if boxes is None or probs is None or len(boxes) == 0 or probs[0] is None:
                    results.append((None, 0.0))
                else:
                    x1, y1, x2, y2 = [int(round(v)) for v in boxes[0]]
                    w, h = max(0, x2 - x1), max(0, y2 - y1)
                    if w < 8 or h < 8:
                        results.append((None, 0.0))
                    else:
                        results.append(((x1, y1, w, h), float(np.clip(probs[0], 0.0, 1.0))))
            return results
        except Exception:
            pass
    return [_detect_primary_face(f, detector) for f in frames_rgb]


def _detect_primary_face(
    rgb_frame: np.ndarray,
    detector: tuple[str, object],
) -> tuple[tuple[int, int, int, int] | None, float]:
    """Detect the primary face bounding box (x, y, w, h) and confidence in an RGB frame."""
    kind, obj = detector
    if kind == "mtcnn" and obj is not None:
        boxes, probs = obj.detect(rgb_frame)
        if boxes is None or probs is None or len(boxes) == 0 or probs[0] is None:
            return None, 0.0
        x1, y1, x2, y2 = [int(round(v)) for v in boxes[0]]
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        if w < 8 or h < 8:
            return None, 0.0
        return (x1, y1, w, h), float(np.clip(probs[0], 0.0, 1.0))

    if kind == "haar" and obj is not None:
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
        faces = obj.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))
        if len(faces) == 0:
            return None, 0.0
        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        area_ratio = float(w * h) / float(max(1, rgb_frame.shape[0] * rgb_frame.shape[1]))
        conf = float(np.clip(0.55 + min(0.40, area_ratio * 2.5), 0.55, 0.95))
        return (int(x), int(y), int(w), int(h)), conf

    return None, 0.0


def extract_face_track(
    video_path: str | Path,
    num_frames: int = 16,
    face_size: int = 224,
) -> FaceTrackData:
    """Sample frames uniformly from a video and extract aligned face crops plus quality metadata."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        frames_rgb = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames_rgb:
            raise ValueError(f"Video has zero readable frames: {video_path}")
        indices = np.linspace(0, len(frames_rgb) - 1, num_frames, dtype=int)
        sampled = [frames_rgb[i] for i in indices]
    else:
        indices = np.linspace(0, max(0, total_frames - 1), num_frames, dtype=int)
        sampled = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            sampled.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if not sampled:
            raise ValueError(f"Failed to decode sampled frames from {video_path}")
        while len(sampled) < num_frames:
            sampled.append(sampled[-1])

    detector = _get_face_detector()
    detections = _detect_faces_batch(sampled, detector)

    crops_tensor = []
    raw_crops: list[np.ndarray] = []
    valid_mask = np.zeros(len(sampled), dtype=bool)
    confidences = np.zeros(len(sampled), dtype=np.float32)
    bbox_areas = np.zeros(len(sampled), dtype=np.float32)
    sharpness = np.zeros(len(sampled), dtype=np.float32)

    for i, (frame, (bbox, conf)) in enumerate(zip(sampled, detections)):
        fh, fw = frame.shape[:2]
        if bbox is not None:
            x, y, w, h = bbox
            pad = int(0.15 * max(w, h))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(fw, x + w + pad)
            y2 = min(fh, y + h + pad)
            roi = frame[y1:y2, x1:x2]
            valid_mask[i] = True
            confidences[i] = conf
            bbox_areas[i] = float(w * h) / float(max(1, fh * fw))
        else:
            # Center crop fallback so downstream tensor shapes stay consistent, marked invalid
            side = min(fh, fw)
            y1 = (fh - side) // 2
            x1 = (fw - side) // 2
            roi = frame[y1 : y1 + side, x1 : x1 + side]

        resized = cv2.resize(roi, (face_size, face_size), interpolation=cv2.INTER_LINEAR)
        raw_crops.append(resized)
        gray_roi = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        sharpness[i] = float(cv2.Laplacian(gray_roi, cv2.CV_64F).var())

        norm = resized.astype(np.float32) / 255.0
        norm = (norm - IMAGENET_MEAN) / IMAGENET_STD
        crops_tensor.append(torch.from_numpy(norm.transpose(2, 0, 1)))

    return FaceTrackData(
        crops=torch.stack(crops_tensor, dim=0),
        raw_crops=raw_crops,
        valid_mask=valid_mask,
        confidences=confidences,
        bbox_areas=bbox_areas,
        sharpness_scores=sharpness,
    )
