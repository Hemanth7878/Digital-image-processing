"""Dynamic dataset discovery, integrity auditing, duplicate/leakage detection, and splitting."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from config import DATASET_IMAGE_EXTENSIONS, DATASET_SUMMARY_PATH, RANDOM_SEED, resolve_dataset_dir

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}


def _extract_patient_id(filename: str) -> str | None:
    """Attempt conservative patient-ID extraction from structured medical filenames."""
    stem = Path(filename).stem
    patterns = [
        r"(patient[_\-]?\d+)",
        r"(pat[_\-]?\d+)",
        r"(subj(?:ect)?[_\-]?\d+)",
        r"(study[_\-]?\d+)",
        r"^(P\d{3,})",
    ]
    for pat in patterns:
        m = re.search(pat, stem, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return None


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in DATASET_IMAGE_EXTENSIONS


def detect_dataset_structure(dataset_dir: Path | str | None = None) -> dict[str, Any]:
    """Detect whether dataset uses split folders (train/val/test) or flat class folders."""
    root = Path(dataset_dir) if dataset_dir else resolve_dataset_dir()
    if root is None or not root.exists():
        return {"exists": False, "root": None, "mode": "missing", "splits": {}, "classes": []}

    subdirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    matched_splits: dict[str, Path] = {}
    for d in subdirs:
        key = SPLIT_ALIASES.get(d.name.lower())
        if key:
            matched_splits[key] = d

    if matched_splits:
        classes_set: set[str] = set()
        split_map: dict[str, list[str]] = {}
        for sp, sp_path in matched_splits.items():
            cls_dirs = sorted([d.name for d in sp_path.iterdir() if d.is_dir() and not d.name.startswith(".")])
            split_map[sp] = cls_dirs
            classes_set.update(cls_dirs)
        return {
            "exists": True,
            "root": str(root.resolve()),
            "mode": "presplit",
            "splits": {k: str(v.resolve()) for k, v in matched_splits.items()},
            "split_classes": split_map,
            "classes": sorted(classes_set),
        }

    # Flat class folder layout: dataset/<class_name>/*.jpg
    cls_dirs = sorted([d.name for d in subdirs])
    return {
        "exists": True,
        "root": str(root.resolve()),
        "mode": "flat",
        "splits": {"all": str(root.resolve())},
        "split_classes": {"all": cls_dirs},
        "classes": cls_dirs,
    }


def scan_dataset(
    dataset_dir: Path | str | None = None,
    save_summary: bool = True,
    summary_path: Path = DATASET_SUMMARY_PATH,
) -> dict[str, Any]:
    """Thoroughly inspect dataset images, formats, duplicates, leakage, and patient IDs."""
    struct = detect_dataset_structure(dataset_dir)
    if not struct["exists"]:
        return {"exists": False, "error": "Dataset directory not found locally."}

    root = Path(struct["root"])
    classes = struct["classes"]
    records: list[dict[str, Any]] = []
    extensions: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    corrupted: list[dict[str, str]] = []
    zero_byte: list[str] = []
    animated_gifs: list[str] = []
    md5_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    patient_ids_found: set[str] = set()
    class_split_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for split_name, sp_str in struct["splits"].items():
        sp_path = Path(sp_str)
        for cls_name in classes:
            cls_dir = sp_path / cls_name
            if not cls_dir.exists() or not cls_dir.is_dir():
                continue
            files = sorted([f for f in cls_dir.iterdir() if f.is_file()])
            for f in files:
                rel = str(f.relative_to(root))
                ext = f.suffix.lower()
                extensions[ext] += 1
                size_bytes = f.stat().st_size
                if size_bytes == 0:
                    zero_byte.append(rel)
                    continue
                if not _is_image_file(f):
                    continue
                try:
                    raw = f.read_bytes()
                    md5_hash = hashlib.md5(raw).hexdigest()
                    with Image.open(f) as im:
                        im.verify()
                    with Image.open(f) as im:
                        mode = im.mode
                        w, h = im.size
                        n_frames = getattr(im, "n_frames", 1)
                    modes[mode] += 1
                    widths.append(w)
                    heights.append(h)
                    if n_frames > 1:
                        animated_gifs.append(rel)
                    pid = _extract_patient_id(f.name)
                    if pid:
                        patient_ids_found.add(pid)
                    rec = {
                        "path": str(f.resolve()),
                        "rel_path": rel,
                        "filename": f.name,
                        "split": split_name,
                        "class_name": cls_name,
                        "ext": ext,
                        "mode": mode,
                        "width": w,
                        "height": h,
                        "size_bytes": size_bytes,
                        "md5": md5_hash,
                        "patient_id": pid,
                    }
                    records.append(rec)
                    md5_map[md5_hash].append(rec)
                    class_split_counts[cls_name][split_name] += 1
                except Exception as exc:
                    corrupted.append({"file": rel, "error": str(exc)})

    # Duplicate & leakage analysis
    dup_groups = {h: items for h, items in md5_map.items() if len(items) > 1}
    cross_split_groups = []
    cross_class_groups = []
    within_split_count = 0
    for h, items in dup_groups.items():
        splits_set = {x["split"] for x in items}
        classes_set = {x["class_name"] for x in items}
        if len(splits_set) > 1:
            cross_split_groups.append({
                "md5": h[:10],
                "files": [x["rel_path"] for x in items],
                "splits": sorted(splits_set),
                "classes": sorted(classes_set),
            })
        else:
            within_split_count += 1
        if len(classes_set) > 1:
            cross_class_groups.append({
                "md5": h[:10],
                "files": [x["rel_path"] for x in items],
                "classes": sorted(classes_set),
            })

    # Train/test MD5 overlap lookup (for honest leakage-free test evaluation)
    train_hashes = {r["md5"] for r in records if r["split"] == "train"}
    leaked_test_files = [
        r["rel_path"] for r in records if r["split"] == "test" and r["md5"] in train_hashes
    ]

    # Build class distribution table
    class_dist = []
    totals = []
    for cls_name in classes:
        tr = int(class_split_counts[cls_name].get("train", 0))
        va = int(class_split_counts[cls_name].get("val", 0))
        te = int(class_split_counts[cls_name].get("test", 0))
        al = int(class_split_counts[cls_name].get("all", 0))
        tot = tr + va + te + al
        totals.append(tot)
        class_dist.append({
            "Class": cls_name,
            "Train": tr,
            "Val": va,
            "Test": te,
            "All (Unsplit)": al,
            "Total": tot,
        })

    imbalance_ratio = round(max(totals) / max(min(totals), 1), 2) if totals else 1.0
    task_type = "Binary Classification" if len(classes) == 2 else f"Multiclass Classification ({len(classes)} classes)"
    has_normal_class = any("normal" in c.lower() or "healthy" in c.lower() for c in classes)

    patient_coverage = len(patient_ids_found)
    if patient_coverage >= 5:
        patient_note = f"Structured patient IDs detected ({patient_coverage} unique IDs)."
    else:
        patient_note = (
            "No structured patient identifiers detected in filenames (appears to be a "
            "multi-source web-scraped dataset); strict patient-level grouping is unavailable. "
            "Exact MD5 hash grouping is used instead to prevent duplicate leakage."
        )

    summary = {
        "exists": True,
        "root": struct["root"],
        "structure_mode": struct["mode"],
        "splits_found": sorted(struct["splits"].keys()),
        "classes": classes,
        "num_classes": len(classes),
        "task_type": task_type,
        "has_normal_class": has_normal_class,
        "total_images": len(records),
        "split_totals": {sp: sum(1 for r in records if r["split"] == sp) for sp in sorted(struct["splits"].keys())},
        "class_distribution": class_dist,
        "min_class_count": min(totals) if totals else 0,
        "max_class_count": max(totals) if totals else 0,
        "imbalance_ratio": imbalance_ratio,
        "extensions": dict(extensions),
        "color_modes": dict(modes),
        "width_stats": {
            "min": int(min(widths)) if widths else 0,
            "median": int(np.median(widths)) if widths else 0,
            "max": int(max(widths)) if widths else 0,
        },
        "height_stats": {
            "min": int(min(heights)) if heights else 0,
            "median": int(np.median(heights)) if heights else 0,
            "max": int(max(heights)) if heights else 0,
        },
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted[:20],
        "zero_byte_count": len(zero_byte),
        "animated_gif_count": len(animated_gifs),
        "animated_gifs": animated_gifs[:10],
        "dup_groups_count": len(dup_groups),
        "extra_dup_files": int(sum(len(v) - 1 for v in dup_groups.values())),
        "within_split_dup_groups": within_split_count,
        "cross_split_dup_groups": len(cross_split_groups),
        "cross_split_examples": cross_split_groups[:10],
        "cross_class_dup_groups": len(cross_class_groups),
        "cross_class_examples": cross_class_groups[:10],
        "leaked_test_file_count": len(leaked_test_files),
        "patient_id_note": patient_note,
    }

    if save_summary:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {"summary": summary, "records": records}


def load_cached_summary(summary_path: Path = DATASET_SUMMARY_PATH) -> dict[str, Any] | None:
    if summary_path.exists():
        try:
            return json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def prepare_splits(
    dataset_dir: Path | str | None = None,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    clean_conflicting_train_dups: bool = True,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Create leakage-aware train/val/test DataFrames without touching test during training.

    - Preserves existing `test/` split when present.
    - Creates a stratified, MD5-hash-grouped `val/` split from `train/` if `val/` is absent.
    - Optionally flags/drops exact conflicting-label duplicates inside `train/` to reduce label noise.
    - Marks `in_train_md5` on `test` records so evaluation can report both full-test and leakage-free metrics.
    """
    scanned = scan_dataset(dataset_dir=dataset_dir, save_summary=True)
    if "error" in scanned:
        raise FileNotFoundError(scanned["error"])

    summary = scanned["summary"]
    records = scanned["records"]
    df = pd.DataFrame(records)
    classes = sorted(summary["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    df["label"] = df["class_name"].map(class_to_idx)

    # Group ID uses patient_id if present (non-null), otherwise MD5 hash (keeps exact duplicates together)
    df["group_id"] = df.apply(
        lambda r: str(r["patient_id"]) if pd.notna(r["patient_id"]) and str(r["patient_id"]).strip() else str(r["md5"]),
        axis=1,
    )

    splits_found = set(summary["splits_found"])
    if "train" in splits_found and "test" in splits_found:
        train_pool = df[df["split"] == "train"].reset_index(drop=True)
        test_df = df[df["split"] == "test"].reset_index(drop=True)
        if "val" in splits_found:
            train_df = train_pool.copy()
            val_df = df[df["split"] == "val"].reset_index(drop=True)
        else:
            # Remove exact duplicate hashes that carry conflicting labels inside train_pool if requested
            if clean_conflicting_train_dups:
                label_nunique = train_pool.groupby("md5")["label"].nunique()
                conflicting_md5 = set(label_nunique[label_nunique > 1].index)
                clean_pool = train_pool[~train_pool["md5"].isin(conflicting_md5)].reset_index(drop=True)
                if len(clean_pool) >= len(classes) * 5:
                    train_pool = clean_pool

            # Stratified grouped split so identical MD5/patient never splits between train and val
            n_splits = max(2, int(round(1.0 / max(val_ratio, 0.1))))
            try:
                sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                tr_idx, va_idx = next(sgkf.split(train_pool, train_pool["label"], train_pool["group_id"]))
            except Exception:
                sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
                tr_idx, va_idx = next(sss.split(train_pool, train_pool["label"]))
            train_df = train_pool.iloc[tr_idx].reset_index(drop=True)
            val_df = train_pool.iloc[va_idx].reset_index(drop=True)
    else:
        # Flat dataset: create stratified grouped train/val/test splits
        sgkf_test = StratifiedGroupKFold(n_splits=max(2, int(round(1.0 / max(test_ratio, 0.1)))), shuffle=True, random_state=seed)
        rem_idx, te_idx = next(sgkf_test.split(df, df["label"], df["group_id"]))
        rem_df = df.iloc[rem_idx].reset_index(drop=True)
        test_df = df.iloc[te_idx].reset_index(drop=True)
        sgkf_val = StratifiedGroupKFold(n_splits=max(2, int(round(1.0 / max(val_ratio, 0.1)))), shuffle=True, random_state=seed)
        tr_idx, va_idx = next(sgkf_val.split(rem_df, rem_df["label"], rem_df["group_id"]))
        train_df = rem_df.iloc[tr_idx].reset_index(drop=True)
        val_df = rem_df.iloc[va_idx].reset_index(drop=True)

    train_val_hashes = set(train_df["md5"]).union(set(val_df["md5"]))
    test_df = test_df.copy()
    test_df["in_train_or_val_md5"] = test_df["md5"].isin(train_val_hashes)

    return {
        "summary": summary,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }


def sample_images_by_class(
    dataset_dir: Path | str | None = None,
    split: str = "train",
    max_per_class: int = 1,
) -> list[dict[str, str]]:
    """Return sample image paths per class for dashboard previews."""
    struct = detect_dataset_structure(dataset_dir)
    if not struct["exists"]:
        return []
    sp_key = split if split in struct["splits"] else next(iter(struct["splits"].keys()))
    sp_path = Path(struct["splits"][sp_key])
    samples = []
    for cls_name in struct["classes"]:
        cdir = sp_path / cls_name
        if not cdir.exists():
            continue
        imgs = [f for f in sorted(cdir.iterdir()) if _is_image_file(f)]
        for f in imgs[:max_per_class]:
            samples.append({"class_name": cls_name, "path": str(f.resolve()), "filename": f.name})
    return samples
