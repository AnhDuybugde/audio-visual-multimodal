"""Create once, reuse everywhere: segment-level stratified train/val + robot test."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from .protocol import CLASS_TO_IDX, CLASSES, PaperConfig, Paths

FILENAME_RE = re.compile(
    r"^(?P<prefix>.+)_segment_(?P<segment_id>\d+)_window_(?P<window_id>\d+)"
    r"_(?P<window_label>ambient|contact)\.(?P<ext>wav|jpg|jpeg|png)$",
    re.IGNORECASE,
)

SPLIT_READY_FLAG = "SPLIT_READY.json"


def parse_name(path_like: str) -> dict[str, Any]:
    name = Path(path_like).name
    m = FILENAME_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognized filename: {name}")
    return {
        "prefix": m.group("prefix"),
        "segment_id": int(m.group("segment_id")),
        "window_id": int(m.group("window_id")),
        "window_label": m.group("window_label").lower(),
    }


def _load_domain(domain: str, root: Path) -> tuple[list[dict], list[dict]]:
    csv_path = root / "dataset.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    rows: list[dict] = []
    issues: list[dict] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            cat = r["category"].strip().lower()
            if cat not in CLASS_TO_IDX:
                issues.append(
                    {"domain": domain, "row": i, "issue": "unknown_category", "category": cat}
                )
                continue
            try:
                meta = parse_name(r["audio_file"])
            except ValueError as e:
                issues.append(
                    {"domain": domain, "row": i, "issue": "parse_fail", "detail": str(e)}
                )
                continue
            audio_rel = r["audio_file"].replace("\\", "/")
            image_rel = r["image_file"].replace("\\", "/")
            a_ok = (root / audio_rel).is_file()
            i_ok = (root / image_rel).is_file()
            rec = {
                "domain": domain,
                "class": cat,
                "label_idx": CLASS_TO_IDX[cat],
                "prefix": meta["prefix"],
                "segment_id": meta["segment_id"],
                "window_id": meta["window_id"],
                "window_label": meta["window_label"],
                "audio_rel": audio_rel,
                "image_rel": image_rel,
                "audio_path": str(root / audio_rel),
                "image_path": str(root / image_rel),
                "audio_exists": a_ok,
                "image_exists": i_ok,
                "is_complete": a_ok and i_ok,
                "segment_key": f"{domain}::{meta['prefix']}::segment_{meta['segment_id']}",
            }
            if not rec["is_complete"]:
                issues.append(
                    {
                        "domain": domain,
                        "row": i,
                        "issue": "missing_file",
                        "category": cat,
                        "segment_key": rec["segment_key"],
                        "window_id": rec["window_id"],
                        "audio_file": audio_rel,
                        "image_file": image_rel,
                        "audio_exists": int(a_ok),
                        "image_exists": int(i_ok),
                    }
                )
            rows.append(rec)
    return rows, issues


def _splits_write_dir(paths: Paths) -> Path:
    """Notebook 00 always writes under working output (not /kaggle/input)."""
    d = paths.splits_write_dir or paths.splits_dir
    if str(d).replace("\\", "/").startswith("/kaggle/input"):
        d = paths.output_dir / "splits"
    d.mkdir(parents=True, exist_ok=True)
    return d


def create_fixed_splits(paths: Paths, cfg: PaperConfig) -> dict[str, Any]:
    """Run once in notebook 00. All experiment notebooks only load these CSVs."""
    paths.ensure()
    out_dir = _splits_write_dir(paths)
    # so subsequent load_splits in same session sees them
    paths.splits_dir = out_dir

    probe_rows, probe_issues = _load_domain("probe", paths.probe_dir)
    robot_rows, robot_issues = _load_domain("robot", paths.robot_dir)
    issues = probe_issues + robot_issues
    pd.DataFrame(issues).to_csv(out_dir / "data_issues.csv", index=False)

    def keep(rows: list[dict]) -> list[dict]:
        if cfg.skip_missing_files:
            return [r for r in rows if r["is_complete"]]
        return rows

    probe = keep(probe_rows)
    robot = keep(robot_rows)

    # segment-level on probe
    seg_map: dict[str, list[dict]] = defaultdict(list)
    for r in probe:
        seg_map[r["segment_key"]].append(r)

    seg_records = []
    for sk, group in seg_map.items():
        cats = {g["class"] for g in group}
        if len(cats) != 1:
            raise ValueError(f"Mixed classes in {sk}: {cats}")
        seg_records.append(
            {
                "segment_key": sk,
                "class": next(iter(cats)),
                "n_windows": len(group),
                "domain": "probe",
            }
        )
    seg_df = pd.DataFrame(seg_records)

    train_seg, val_seg = train_test_split(
        seg_df,
        test_size=cfg.val_ratio,
        random_state=cfg.seed,
        stratify=seg_df["class"],
    )
    train_keys = set(train_seg["segment_key"])
    val_keys = set(val_seg["segment_key"])
    assert train_keys.isdisjoint(val_keys)

    def expand(keys: set[str], split: str) -> pd.DataFrame:
        out = []
        for sk in keys:
            for r in seg_map[sk]:
                out.append({**r, "split": split})
        return pd.DataFrame(out)

    train_df = expand(train_keys, "train")
    val_df = expand(val_keys, "val")
    test_df = pd.DataFrame([{**r, "split": "test"} for r in robot])

    train_df.to_csv(out_dir / "train_samples.csv", index=False)
    val_df.to_csv(out_dir / "val_samples.csv", index=False)
    test_df.to_csv(out_dir / "test_samples.csv", index=False)

    test_seg_map: dict[str, list[dict]] = defaultdict(list)
    for r in robot:
        test_seg_map[r["segment_key"]].append(r)
    test_seg_rows = [
        {
            "segment_key": sk,
            "class": g[0]["class"],
            "n_windows": len(g),
            "domain": "robot",
            "split": "test",
        }
        for sk, g in test_seg_map.items()
    ]
    catalog = pd.concat(
        [
            train_seg.assign(split="train"),
            val_seg.assign(split="val"),
            pd.DataFrame(test_seg_rows),
        ],
        ignore_index=True,
    )
    catalog.to_csv(out_dir / "segments_catalog.csv", index=False)

    def summary(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby(["split", "class"]).size().unstack(fill_value=0)
        for c in CLASSES:
            if c not in g.columns:
                g[c] = 0
        g = g[list(CLASSES)]
        g["TOTAL"] = g.sum(axis=1)
        return g.reset_index()

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    sample_sum = summary(all_df)
    sample_sum.to_csv(out_dir / "summary_samples_by_class.csv", index=False)

    seg_sum = (
        all_df.drop_duplicates("segment_key")
        .groupby(["split", "class"])
        .size()
        .unstack(fill_value=0)
    )
    for c in CLASSES:
        if c not in seg_sum.columns:
            seg_sum[c] = 0
    seg_sum = seg_sum[list(CLASSES)]
    seg_sum["TOTAL"] = seg_sum.sum(axis=1)
    seg_sum = seg_sum.reset_index()
    seg_sum.to_csv(out_dir / "summary_segments_by_class.csv", index=False)

    meta = {
        "seed": cfg.seed,
        "val_ratio": cfg.val_ratio,
        "skip_missing_files": cfg.skip_missing_files,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_train_segments": len(train_keys),
        "n_val_segments": len(val_keys),
        "n_test_segments": test_df["segment_key"].nunique(),
        "n_issues": len(issues),
        "class_counts_train": Counter(train_df["class"]),
        "probe_dir": str(paths.probe_dir),
        "robot_dir": str(paths.robot_dir),
        "data_root": str(paths.data_root),
        "splits_dir": str(out_dir),
    }
    # Counter not JSON-serializable as-is
    meta["class_counts_train"] = dict(meta["class_counts_train"])
    with (out_dir / SPLIT_READY_FLAG).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    cfg.save(paths.output_dir / "shared_config.json")
    return meta


def splits_ready(paths: Paths) -> bool:
    return (paths.splits_dir / SPLIT_READY_FLAG).is_file() and all(
        (paths.splits_dir / name).is_file()
        for name in ("train_samples.csv", "val_samples.csv", "test_samples.csv")
    )


def _domain_root(row, paths: Paths) -> Path:
    domain = str(row.get("domain", "probe"))
    split = str(row.get("split", ""))
    if domain == "robot" or split == "test":
        return paths.robot_dir
    return paths.probe_dir


def _rebind_media_paths(df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """Rebuild absolute media paths from relative columns + current data roots.

    Split CSVs from notebook 00 may store absolute paths from that session;
    rebinding keeps 01–05 correct when mounts differ.
    """
    df = df.copy()

    def _audio_path(row) -> str:
        rel = row["audio_rel"] if "audio_rel" in row.index else None
        if rel is None or (isinstance(rel, float) and pd.isna(rel)):
            return str(row.get("audio_path", ""))
        return str(_domain_root(row, paths) / rel)

    def _image_path(row) -> str:
        rel = row["image_rel"] if "image_rel" in row.index else None
        if rel is None or (isinstance(rel, float) and pd.isna(rel)):
            return str(row.get("image_path", ""))
        return str(_domain_root(row, paths) / rel)

    if "audio_rel" in df.columns:
        df["audio_path"] = df.apply(_audio_path, axis=1)
    if "image_rel" in df.columns:
        df["image_path"] = df.apply(_image_path, axis=1)
    return df


def load_splits(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not splits_ready(paths):
        raise FileNotFoundError(
            f"Fixed splits missing under {paths.splits_dir}.\n"
            "Run notebook 00_shared_setup.ipynb first, then either:\n"
            "  • keep outputs in /kaggle/working/paper_impl/splits, or\n"
            "  • add 00 notebook output as input "
            "(expected: /kaggle/input/notebooks/duyem54/00-shared-setup).\n"
            f"nb00_input={paths.nb00_input}"
        )
    train_df = pd.read_csv(paths.splits_dir / "train_samples.csv")
    val_df = pd.read_csv(paths.splits_dir / "val_samples.csv")
    test_df = pd.read_csv(paths.splits_dir / "test_samples.csv")
    train_df = _rebind_media_paths(train_df, paths)
    val_df = _rebind_media_paths(val_df, paths)
    test_df = _rebind_media_paths(test_df, paths)
    return train_df, val_df, test_df

