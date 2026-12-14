"""Real-dataset manifest builders, split-zip reader, and cross-split duplicate/overlap auditors."""

from __future__ import annotations

import bisect
import hashlib
import io
import json
import os
import zipfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from deepfake_fusion.data.manifests import ManifestSample, audit_split_group_leakage, save_manifest, summarize_paired_stream_counts


class SplitZipReader(io.RawIOBase):
    """Read-only seekable file-like view over multi-part `.zip.001..N` archives."""

    def __init__(self, part_paths: list[Path]) -> None:
        super().__init__()
        self.paths = [Path(p) for p in sorted(part_paths)]
        if not self.paths:
            raise ValueError("No split zip parts provided.")
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.offsets = [0]
        for sz in self.sizes:
            self.offsets.append(self.offsets[-1] + sz)
        self.total = self.offsets[-1]
        self.pos = 0
        self._files = [open(p, "rb") for p in self.paths]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.pos, self.total))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.total - self.pos
        out = bytearray()
        while size > 0 and self.pos < self.total:
            idx = bisect.bisect_right(self.offsets, self.pos) - 1
            local_off = self.pos - self.offsets[idx]
            take = min(size, self.sizes[idx] - local_off)
            fh = self._files[idx]
            fh.seek(local_off)
            chunk = fh.read(take)
            if not chunk:
                break
            out.extend(chunk)
            self.pos += len(chunk)
            size -= len(chunk)
        return bytes(out)

    def close(self) -> None:
        for fh in self._files:
            fh.close()
        super().close()


def inspect_lavdf_archive(archive_parts: list[Path], extract_meta_dir: Path | None = None) -> dict[str, Any]:
    """Inspect LAV-DF split zip without extracting video payloads (optionally extracts metadata JSONs)."""
    reader = SplitZipReader(archive_parts)
    try:
        with zipfile.ZipFile(reader) as zf:
            split_bytes: dict[str, int] = defaultdict(int)
            split_counts: dict[str, int] = defaultdict(int)
            for info in zf.infolist():
                parts = info.filename.split("/")
                sp = parts[1] if len(parts) > 1 else parts[0]
                split_bytes[sp] += info.file_size
                if not info.is_dir():
                    split_counts[sp] += 1

            meta_bytes = zf.read("LAV-DF/metadata.min.json")
            if extract_meta_dir is not None:
                extract_meta_dir.mkdir(parents=True, exist_ok=True)
                for member in ("LAV-DF/README.md", "LAV-DF/metadata.min.json", "LAV-DF/metadata.json"):
                    if member in zf.namelist():
                        rel = Path(member).name
                        (extract_meta_dir / rel).write_bytes(zf.read(member))
    finally:
        reader.close()

    records = json.loads(meta_bytes.decode("utf-8"))
    return {
        "compressed_gb": round(sum(os.path.getsize(p) for p in archive_parts) / 1e9, 3),
        "uncompressed_gb": round(sum(split_bytes.values()) / 1e9, 3),
        "split_gb": {k: round(v / 1e9, 3) for k, v in sorted(split_bytes.items()) if k},
        "split_file_counts": dict(sorted(split_counts.items())),
        "metadata_records": len(records),
    }


def extract_lavdf_members(
    archive_parts: list[Path],
    dest_dir: Path,
    prefixes: tuple[str, ...] = ("LAV-DF/test/", "LAV-DF/metadata"),
) -> int:
    """Extract selected prefixes (or full archive) from LAV-DF split zip while preserving archives."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    reader = SplitZipReader(archive_parts)
    try:
        with zipfile.ZipFile(reader) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not any(info.filename.startswith(pfx) for pfx in prefixes):
                    continue
                rel = Path(info.filename)
                if rel.parts[0] == "LAV-DF":
                    rel = Path(*rel.parts[1:])
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or target.stat().st_size != info.file_size:
                    with zf.open(info) as src, open(target, "wb") as dst:
                        while True:
                            buf = src.read(1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
                extracted += 1
    finally:
        reader.close()
    return extracted


def build_lavdf_manifest(metadata_json_path: str | Path, split_filter: str | None = None) -> list[ManifestSample]:
    """Convert LAV-DF metadata(.min).json into normalized ManifestSample records."""
    records = json.loads(Path(metadata_json_path).read_text(encoding="utf-8"))
    samples: list[ManifestSample] = []
    for rec in records:
        sp = str(rec.get("split", "test"))
        if split_filter is not None and sp != split_filter:
            continue
        mod_a = bool(rec.get("modify_audio", False))
        mod_v = bool(rec.get("modify_video", False))
        if mod_a and mod_v:
            mtype = "dual_stream"
        elif mod_a:
            mtype = "audio_only"
        elif mod_v:
            mtype = "visual_only"
        else:
            mtype = "real"
        rel_file = str(rec["file"])
        orig = rec.get("original") or rel_file
        samples.append(
            ManifestSample(
                sample_id=f"lavdf_{Path(rel_file).stem}",
                path=rel_file,
                label=int(mod_a or mod_v),
                modality="video",
                manipulation_type=mtype,
                dataset="LAV-DF",
                split=sp,
                audio_label=int(mod_a),
                visual_label=int(mod_v),
                group_id=str(orig),
                source_clip_id=str(orig),
                speaker_id=None,
                generator=",".join(
                    p for p in [
                        "audio_edit" if mod_a else "",
                        "video_edit" if mod_v else "",
                    ] if p
                ) or "real",
            )
        )
    return samples


def build_ffpp_c23_manifest(
    ffpp_root: str | Path,
    splits_dir: str | Path,
    include_methods: tuple[str, ...] = ("original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"),
) -> list[ManifestSample]:
    """Build group-disjoint FaceForensics++ c23 manifest using official train/val/test pair splits."""
    root = Path(ffpp_root)
    sdir = Path(splits_dir)
    id_to_split: dict[str, str] = {}
    for sp in ("train", "val", "test"):
        sp_file = sdir / f"{sp}.json"
        if not sp_file.exists():
            continue
        for a, b in json.loads(sp_file.read_text(encoding="utf-8")):
            id_to_split[str(a)] = sp
            id_to_split[str(b)] = sp

    samples: list[ManifestSample] = []
    for method in include_methods:
        mdir = root / method
        if not mdir.exists():
            continue
        is_real = method == "original"
        for vid in sorted(mdir.glob("*.mp4")):
            stem = vid.stem
            # Manipulated FF++ videos are named `<target>_<source>.mp4`; keep target ID as primary group
            orig_id = stem if is_real else stem.split("_")[0]
            split = id_to_split.get(orig_id, "unassigned")
            samples.append(
                ManifestSample(
                    sample_id=f"ffpp_{method}_{stem}",
                    path=f"{method}/{vid.name}",
                    label=0 if is_real else 1,
                    modality="video",
                    manipulation_type="real" if is_real else "visual_only",
                    dataset="FaceForensics++_C23",
                    split=split,
                    audio_label=0,
                    visual_label=0 if is_real else 1,
                    group_id=f"ffpp_src_{orig_id}",
                    source_clip_id=f"ffpp_src_{orig_id}",
                    generator="real" if is_real else method,
                )
            )
    return samples


def audit_duplicate_images_sha256(samples: list[ManifestSample], root_dir: str | Path) -> dict[str, Any]:
    """Detect exact duplicate genuine/fake images across splits via SHA-256 content hash."""
    root = Path(root_dir)
    hash_to_splits: dict[str, set[str]] = defaultdict(set)
    hash_to_ids: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        p = root / s.path
        if not p.exists():
            continue
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        hash_to_splits[digest].add(s.split)
        hash_to_ids[digest].append(s.sample_id)

    cross_split_dups = {h: hash_to_ids[h] for h, sp in hash_to_splits.items() if len(sp) > 1}
    return {
        "checked_files": sum(len(v) for v in hash_to_ids.values()),
        "cross_split_duplicate_hashes": len(cross_split_dups),
        "passed": len(cross_split_dups) == 0,
    }


def _find_protocol_file(proto_dir: Path, split_tag: str) -> Path | None:
    patterns = (
        f"ASVspoof2019.LA.cm.{split_tag}.trn.txt",
        f"ASVspoof2019.LA.cm.{split_tag}.trl.txt",
        f"*{split_tag}*.txt",
    )
    for pat in patterns:
        hits = sorted(proto_dir.glob(pat))
        if hits:
            return hits[0]
    return None


def build_asvspoof2019_la_manifest(la_root: str | Path) -> list[ManifestSample]:
    """Build speaker-grouped ASVspoof 2019 LA manifest from CM protocols and `.flac` files."""
    root = Path(la_root)
    if (root / "LA").is_dir() and (root / "LA" / "ASVspoof2019_LA_cm_protocols").is_dir():
        root = root / "LA"
    proto_dir = root / "ASVspoof2019_LA_cm_protocols"
    if not proto_dir.is_dir():
        raise FileNotFoundError(
            f"ASVspoof 2019 LA protocol directory not found under {la_root}. "
            "Expected official LA.zip extracted with ASVspoof2019_LA_cm_protocols/."
        )

    samples: list[ManifestSample] = []
    for sp in ("train", "dev", "eval"):
        pfile = _find_protocol_file(proto_dir, sp)
        if pfile is None:
            raise FileNotFoundError(f"Missing CM protocol file for split '{sp}' under {proto_dir}")
        flac_dir = root / f"ASVspoof2019_LA_{sp}" / "flac"
        if not flac_dir.is_dir():
            raise FileNotFoundError(f"Missing ASVspoof 2019 LA audio directory: {flac_dir}")
        available_files = set(os.listdir(flac_dir))

        for line in pfile.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            speaker_id, utt_id, _, system_id, key = parts[:5]
            fname = f"{utt_id}.flac"
            if fname not in available_files:
                continue
            rel_path = f"{root.name}/ASVspoof2019_LA_{sp}/flac/{fname}" if root.parent == Path(la_root) else f"ASVspoof2019_LA_{sp}/flac/{fname}"
            is_spoof = key.lower() != "bonafide"
            samples.append(
                ManifestSample(
                    sample_id=f"asv19la_{sp}_{utt_id}",
                    path=rel_path,
                    label=int(is_spoof),
                    modality="speech",
                    manipulation_type="spoof" if is_spoof else "real",
                    dataset="ASVspoof2019_LA",
                    split=sp,
                    audio_label=int(is_spoof),
                    group_id=f"spk_{speaker_id}",
                    speaker_id=speaker_id,
                    source_clip_id=utt_id,
                    generator="bonafide" if not is_spoof else system_id,
                )
            )
    if not samples:
        raise RuntimeError(f"Found protocols under {proto_dir}, but resolved 0 `.flac` files.")
    return samples


def build_in_the_wild_manifest(itw_root: str | Path) -> list[ManifestSample]:
    """Build speaker-grouped external speech manifest from In-the-Wild `meta.csv` and audio files."""
    root = Path(itw_root)
    if (root / "release_in_the_wild").is_dir():
        root = root / "release_in_the_wild"
    meta_csv = root / "meta.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(
            f"In-the-Wild metadata `meta.csv` not found under {itw_root}. Expected extracted release_in_the_wild.zip."
        )
    df = pd.read_csv(meta_csv)
    col_map = {c.lower(): c for c in df.columns}
    file_col = col_map.get("file") or col_map.get("filename") or col_map.get("path")
    spk_col = col_map.get("speaker")
    lbl_col = col_map.get("label")
    if file_col is None or lbl_col is None:
        raise ValueError(f"Unexpected columns in {meta_csv}: {list(df.columns)}")

    available_itw = set(os.listdir(root))
    samples: list[ManifestSample] = []
    for row in df.to_dict(orient="records"):
        rel = str(row[file_col]).strip()
        if rel not in available_itw and not (root / rel).exists():
            continue
        raw_lbl = str(row[lbl_col]).strip().lower()
        is_fake = raw_lbl in {"spoof", "fake", "1", "ai", "generated"}
        spk = str(row[spk_col]).strip() if spk_col and pd.notna(row[spk_col]) else Path(rel).stem
        norm_spk = spk.lower().replace(" ", "_")
        samples.append(
            ManifestSample(
                sample_id=f"itw_{Path(rel).stem}",
                path=rel,
                label=int(is_fake),
                modality="speech",
                manipulation_type="spoof" if is_fake else "real",
                dataset="In-the-Wild",
                split="eval",
                audio_label=int(is_fake),
                group_id=f"itw_spk_{norm_spk}",
                speaker_id=norm_spk,
                source_clip_id=Path(rel).stem,
                generator="bonafide" if not is_fake else "in_the_wild_spoof",
            )
        )
    if not samples:
        raise RuntimeError(f"Read {meta_csv}, but resolved 0 existing audio files under {root}.")
    return samples


def _genimage_source_group(img_path: Path) -> str:
    """Normalize ImageNet / generator filename stems so duplicate source identities stay grouped."""
    stem = img_path.stem
    parts = stem.split("_")
    # ImageNet stems are often `n01440764_1234` or `<gen>_n01440764_1234`
    for idx, tok in enumerate(parts):
        if tok.startswith("n") and len(tok) == 9 and tok[1:].isdigit() and idx + 1 < len(parts):
            return f"{tok}_{parts[idx + 1]}"
    return stem


def build_genimage_manifest(
    genimage_root: str | Path,
    held_out_generators: tuple[str, ...] = ("Midjourney",),
    seen_generators: tuple[str, ...] | None = None,
    seed: int = 42,
    dedup_across_splits: bool = True,
) -> tuple[list[ManifestSample], dict[str, Any]]:
    """Build generator-disjoint GenImage manifest (fully AI-generated) with SHA-256 duplicate audit."""
    import random

    root = Path(genimage_root)
    if not root.is_dir():
        raise FileNotFoundError(f"GenImage root directory not found: {root}")

    held_set = {g.lower() for g in held_out_generators}
    allowed_seen = {g.lower() for g in seen_generators} if seen_generators else None
    gen_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "train").is_dir())
    if not gen_dirs:
        raise FileNotFoundError(
            f"No GenImage generator packs (`<Generator>/train/{{ai,nature}}`) found under {root}."
        )

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    raw_seen: list[ManifestSample] = []
    held_samples: list[ManifestSample] = []
    seen_names: list[str] = []
    held_names: list[str] = []

    for gdir in gen_dirs:
        gen_name = gdir.name
        is_held = gen_name.lower() in held_set
        if not is_held and allowed_seen is not None and gen_name.lower() not in allowed_seen:
            continue
        (held_names if is_held else seen_names).append(gen_name)

        for folder_split in ("train", "val"):
            for cls_name, lbl in (("nature", 0), ("ai", 1)):
                cdir = gdir / folder_split / cls_name
                if not cdir.is_dir():
                    continue
                for img_p in sorted(cdir.rglob("*")):
                    if not img_p.is_file() or img_p.suffix.lower() not in exts:
                        continue
                    rel = img_p.relative_to(root).as_posix()
                    grp = f"src_{_genimage_source_group(img_p)}"
                    target_split = "test_heldout_gen" if is_held else (
                        "train" if folder_split == "train" else "dev_or_same"
                    )
                    sample = ManifestSample(
                        sample_id=f"gen_{gen_name}_{folder_split}_{cls_name}_{img_p.stem}".replace(" ", "_"),
                        path=rel,
                        label=lbl,
                        modality="image",
                        manipulation_type="fully_generated" if lbl == 1 else "real",
                        dataset="GenImage",
                        split=target_split,
                        group_id=grp,
                        source_clip_id=img_p.stem,
                        generator="imagenet_real" if lbl == 0 else gen_name,
                    )
                    if is_held:
                        held_samples.append(sample)
                    else:
                        raw_seen.append(sample)

    if not seen_names or not held_names:
        raise ValueError(
            f"GenImage requires both seen and held-out generators; found seen={seen_names}, held_out={held_names}."
        )

    # Split seen `val` groups deterministically & class-balanced into seen `dev` vs `test_same_gen`
    rng = random.Random(seed)
    dev_grp_set: set[str] = set()
    for lbl_target in (0, 1):
        lbl_groups = sorted({s.group_id for s in raw_seen if s.split == "dev_or_same" and s.label == lbl_target and s.group_id})
        rng.shuffle(lbl_groups)
        half = max(1, len(lbl_groups) // 2) if lbl_groups else 0
        dev_grp_set.update(lbl_groups[:half])
    seen_samples: list[ManifestSample] = []
    for s in raw_seen:
        if s.split == "dev_or_same":
            sp = "dev" if s.group_id in dev_grp_set else "test_same_gen"
            seen_samples.append(replace(s, split=sp))
        else:
            seen_samples.append(s)

    # Optionally deduplicate identical content hashes across train/dev/test splits (keep train -> dev -> test priority)
    split_priority = {"train": 0, "dev": 1, "test_same_gen": 2, "test_heldout_gen": 3}
    all_samples = sorted(seen_samples + held_samples, key=lambda x: split_priority.get(x.split, 9))
    dropped_dups = 0
    if dedup_across_splits:
        hash_split: dict[str, str] = {}
        filtered: list[ManifestSample] = []
        for s in all_samples:
            digest = hashlib.sha256((root / s.path).read_bytes()).hexdigest()
            prev_split = hash_split.get(digest)
            if prev_split is not None and prev_split != s.split:
                dropped_dups += 1
                continue
            hash_split[digest] = s.split
            filtered.append(s)
        all_samples = filtered

    dup_audit = audit_duplicate_images_sha256(all_samples, root)
    dup_audit["dropped_cross_split_duplicates"] = dropped_dups
    dup_audit["seen_generators"] = seen_names
    dup_audit["held_out_generators"] = held_names
    dup_audit["group_leakage"] = audit_split_group_leakage(all_samples)
    return all_samples, dup_audit


def summarize_and_save_manifest(samples: list[ManifestSample], out_path: str | Path) -> dict[str, Any]:
    """Persist manifest CSV and return split/quadrant/leakage diagnostics."""
    save_manifest(samples, out_path)
    split_counts = pd.Series([s.split for s in samples]).value_counts().to_dict()
    return {
        "manifest_path": str(out_path),
        "total_samples": len(samples),
        "splits": split_counts,
        "quadrants": summarize_paired_stream_counts(samples),
        "group_leakage": audit_split_group_leakage(samples),
    }
