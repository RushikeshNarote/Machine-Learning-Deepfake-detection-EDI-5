"""Deterministic local media fixture generator for end-to-end engineering smoke tests."""

from __future__ import annotations

import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from deepfake_fusion.data.manifests import ManifestSample, group_split_manifest, save_manifest


def _make_speech_wave(
    sr: int = 16000,
    duration_sec: float = 1.6,
    forged: bool = False,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * duration_sec)
    t = np.linspace(0.0, duration_sec, n, endpoint=False, dtype=np.float32)
    f0 = 135.0 + (seed % 7) * 12.0
    speech = (
        0.22 * np.sin(2.0 * np.pi * f0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    )
    # Natural speech envelope with short pause
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.0 * t))
    wav = (speech * env).astype(np.float32)
    if forged:
        # High-frequency metallic vocoder modulation + subtle leading silence artifact
        wav = wav + 0.07 * np.sin(2.0 * np.pi * 3700.0 * t).astype(np.float32)
        lead = int(0.24 * sr)
        wav[:lead] = rng.normal(0.0, 1e-4, size=lead).astype(np.float32)
    else:
        lead = int(0.06 * sr)
        wav[:lead] = rng.normal(0.0, 4e-4, size=lead).astype(np.float32)
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def _write_wav(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_face_pattern(size: int = 112, forged: bool = False, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 210, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    cv2.circle(img, (cx, cy), int(size * 0.34), (185, 145, 125), -1)
    cv2.circle(img, (cx - int(size * 0.12), cy - int(size * 0.08)), max(3, size // 18), (40, 40, 40), -1)
    cv2.circle(img, (cx + int(size * 0.12), cy - int(size * 0.08)), max(3, size // 18), (40, 40, 40), -1)
    cv2.ellipse(img, (cx, cy + int(size * 0.14)), (int(size * 0.10), int(size * 0.04)), 0, 0, 180, (120, 60, 60), 2)
    if forged:
        # Checkerboard frequency artifact on face boundary
        yy, xx = np.indices((size, size))
        checker = (((xx // 4) + (yy // 4)) % 2) * 24
        img = np.clip(img.astype(np.int16) + checker[..., None] - 12, 0, 255).astype(np.uint8)
    else:
        noise = rng.integers(-4, 5, size=img.shape)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def generate_local_fixture_suite(root_dir: str | Path, n_per_class: int = 6, seed: int = 42) -> dict[str, Path]:
    """Create local image, speech, and video fixtures plus group-split manifests."""
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)

    image_samples: list[ManifestSample] = []
    speech_samples: list[ManifestSample] = []
    video_samples: list[ManifestSample] = []

    for i in range(n_per_class * 2):
        is_fake = i >= n_per_class
        gen_name = "gen_b" if (i % 2 == 1 and is_fake) else ("gen_a" if is_fake else "real")
        img_rel = f"images/img_{i:03d}.png"
        arr = _make_face_pattern(112, forged=is_fake, seed=seed + i)
        (root / img_rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(root / img_rel)
        image_samples.append(
            ManifestSample(
                sample_id=f"img_{i:03d}",
                path=img_rel,
                label=int(is_fake),
                modality="image",
                manipulation_type="image_fake" if is_fake else "real",
                dataset="local_fixture_image",
                group_id=f"grp_img_{i // 2}",
                source_clip_id=f"src_img_{i // 2}",
                generator=gen_name,
            )
        )

        wav_rel = f"speech/sp_{i:03d}.wav"
        wav = _make_speech_wave(forged=is_fake, seed=seed + 100 + i)
        _write_wav(root / wav_rel, wav)
        speech_samples.append(
            ManifestSample(
                sample_id=f"sp_{i:03d}",
                path=wav_rel,
                label=int(is_fake),
                modality="speech",
                manipulation_type="speech_fake" if is_fake else "real",
                dataset="local_fixture_speech",
                group_id=f"grp_sp_{i // 2}",
                speaker_id=f"spk_{i % 4:02d}",
                source_clip_id=f"src_sp_{i // 2}",
            )
        )

    quadrants = ["real", "audio_only", "visual_only", "dual_stream"]
    for idx in range(n_per_class * 2):
        mtype = quadrants[idx % len(quadrants)]
        a_fake = mtype in {"audio_only", "dual_stream"}
        v_fake = mtype in {"visual_only", "dual_stream"}
        label = int(a_fake or v_fake)

        vid_rel = f"video/vid_{idx:03d}.avi"
        vid_path = root / vid_rel
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (112, 112))
        base = _make_face_pattern(112, forged=v_fake, seed=seed + 200 + idx)
        for f in range(8):
            shifted = np.roll(base, shift=(f % 3) - 1, axis=1)
            writer.write(cv2.cvtColor(shifted, cv2.COLOR_RGB2BGR))
        writer.release()

        # Sidecar audio WAV for paired AV fixture tests (simulating extracted/paired audio)
        aud_rel = f"video/vid_{idx:03d}.wav"
        _write_wav(root / aud_rel, _make_speech_wave(forged=a_fake, seed=seed + 300 + idx))

        video_samples.append(
            ManifestSample(
                sample_id=f"vid_{idx:03d}",
                path=vid_rel,
                label=label,
                modality="video",
                manipulation_type=mtype,
                dataset="local_fixture_av",
                audio_label=int(a_fake),
                visual_label=int(v_fake),
                group_id=f"grp_vid_{idx // 2}",
                speaker_id=f"id{idx % 4:05d}",
                source_clip_id=f"src_vid_{idx // 2}",
            )
        )

    img_split = group_split_manifest(image_samples, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=seed)
    sp_split = group_split_manifest(speech_samples, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=seed)
    vid_split = group_split_manifest(
        video_samples, {"train": 0.4, "val": 0.2, "fusion_cal": 0.2, "test": 0.2}, seed=seed
    )

    return {
        "image_manifest": save_manifest(img_split, root / "image_manifest.csv"),
        "speech_manifest": save_manifest(sp_split, root / "speech_manifest.csv"),
        "video_manifest": save_manifest(vid_split, root / "video_manifest.csv"),
    }
