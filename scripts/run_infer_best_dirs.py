"""
Infer from extracted best_* checkpoint folders + merge with result_rows_all.md → one CSV.

Mapping (scratch rows already in MD for 02/03/04; folders are the remaining bests):
  best_02_audio_ast  → audio_ast_pretrained
  best_03_audio_clap → audio_clap_pretrained
  best_04_audio_dual → audio_dual_pretrained
  best_05_av_fusion  → av_dual_pretrained  (only one ckpt provided for notebook 05)

Usage:
  C:\\venvs\\dpl\\Scripts\\python.exe scripts/run_infer_best_dirs.py
  C:\\venvs\\dpl\\Scripts\\python.exe scripts/run_infer_best_dirs.py --smoke 2
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.paper.aggregate import build_tables
from src.paper.dataset import build_loaders, load_processors
from src.paper.experiments import get_experiment
from src.paper.metrics import run_eval, save_eval_bundle
from src.paper.models import ContactClassifier, count_params
from src.paper.protocol import PaperConfig, resolve_paths
from src.paper.splits import load_splits

OUTPUT = PROJECT_ROOT / "output" / "paper_impl"
RUNS = OUTPUT / "runs"
MD_PATH = OUTPUT / "result_rows_all.md"
OUT_CSV = OUTPUT / "tables" / "report_all_result_rows.csv"

# extracted dirs at project root → exp_id
DIR_TO_EXP = {
    "best_02_audio_ast": "audio_ast_pretrained",
    "best_03_audio_clap": "audio_clap_pretrained",
    "best_04_audio_dual": "audio_dual_pretrained",
    "best_05_av_fusion": "av_dual_pretrained",
}

_DTYPE_MAP = {
    "FloatStorage": torch.float32,
    "DoubleStorage": torch.float64,
    "HalfStorage": torch.float16,
    "BFloat16Storage": torch.bfloat16,
    "ByteStorage": torch.uint8,
    "CharStorage": torch.int8,
    "ShortStorage": torch.int16,
    "IntStorage": torch.int32,
    "LongStorage": torch.int64,
    "BoolStorage": torch.bool,
    "ComplexFloatStorage": torch.complex64,
    "ComplexDoubleStorage": torch.complex128,
}


def load_checkpoint_dir(src: Path) -> dict:
    """Load torch checkpoint that was extracted from a .pt zip into a folder."""
    src = Path(src)
    if not (src / "data.pkl").is_file():
        raise FileNotFoundError(f"Not a torch extract dir (missing data.pkl): {src}")

    class DirLoader(pickle.Unpickler):
        def __init__(self, file, storage_dir: Path):
            super().__init__(file)
            self.storage_dir = storage_dir
            self.cache: dict = {}
            self.dtypes: dict = {}

        def persistent_load(self, saved_id):
            typename = saved_id[0]
            if isinstance(typename, bytes):
                typename = typename.decode("utf-8")
            if typename != "storage":
                raise RuntimeError(f"Unknown typename {typename}")
            storage_type, key, _location, numel = (
                saved_id[1],
                saved_id[2],
                saved_id[3],
                saved_id[4],
            )
            if isinstance(key, bytes):
                key = key.decode("utf-8")
            if key not in self.cache:
                raw = (self.storage_dir / "data" / str(key)).read_bytes()
                name = getattr(storage_type, "__name__", str(storage_type))
                dtype = _DTYPE_MAP.get(name, torch.float32)
                t = torch.empty(int(numel), dtype=dtype)
                t.untyped_storage().copy_(
                    torch.UntypedStorage.from_buffer(raw, dtype=torch.uint8)
                )
                self.cache[key] = t.untyped_storage()
                self.dtypes[key] = dtype
            return torch.storage.TypedStorage(
                wrap_storage=self.cache[key],
                dtype=self.dtypes[key],
                _internal=True,
            )

    with open(src / "data.pkl", "rb") as f:
        obj = DirLoader(f, src).load()
    if not isinstance(obj, dict) or "model_state" not in obj:
        raise RuntimeError(f"Unexpected checkpoint content in {src}")
    return obj


def parse_result_rows_md(md_path: Path) -> list[dict]:
    text = md_path.read_text(encoding="utf-8")
    rows: list[dict] = []
    for m in re.finditer(r"\{[^{}]*\"exp_id\"[^{}]*\}", text, flags=re.DOTALL):
        try:
            rows.append(json.loads(m.group(0)))
        except json.JSONDecodeError:
            continue
    return rows


def write_result_row(run_dir: Path, row: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result_row.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8"
    )
    pd.DataFrame([row]).to_csv(run_dir / "result_row.csv", index=False)


def seed_from_md() -> None:
    if not MD_PATH.is_file():
        print(f"[WARN] missing {MD_PATH}")
        return
    for row in parse_result_rows_md(MD_PATH):
        exp_id = row["exp_id"]
        write_result_row(RUNS / exp_id, row)
        print(f"[SEED] {exp_id}")


def eval_from_dir(
    exp_id: str,
    ckpt_dir: Path,
    device: str,
    batch_size: int,
    smoke: int,
    force: bool,
) -> dict:
    exp = get_experiment(exp_id)
    paths = resolve_paths(project_root=PROJECT_ROOT)
    paths.ensure()
    run_dir = paths.runs_dir / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)

    out_json = run_dir / "result_row.json"
    if out_json.is_file() and not force:
        # only skip if this row was produced by eval (or already complete for this exp)
        existing = json.loads(out_json.read_text(encoding="utf-8"))
        if existing.get("source") == "eval_from_best_dir" or (
            existing.get("exp_id") == exp_id and "test_multiclass_f1" in existing
            and force is False
            and existing.get("source") == "eval_from_best_dir"
        ):
            print(f"[SKIP] {exp_id} already evaluated")
            return existing
        # if only seeded from another exp, do not skip wrong mapping
        if existing.get("exp_id") == exp_id and existing.get("source") == "eval_from_best_dir":
            return existing

    # Always re-eval when force, or when no eval_from_best_dir yet
    if out_json.is_file() and not force:
        existing = json.loads(out_json.read_text(encoding="utf-8"))
        if existing.get("source") == "eval_from_best_dir":
            print(f"[SKIP] {exp_id}")
            return existing

    cfg_path = paths.output_dir / "shared_config.json"
    cfg = (
        PaperConfig(**json.loads(cfg_path.read_text(encoding="utf-8")))
        if cfg_path.is_file()
        else PaperConfig()
    )
    cfg.num_workers = 0
    cfg.batch_size = batch_size
    cfg.device = device
    cfg.amp = device.startswith("cuda")

    print(f"\n[LOAD CKPT] {ckpt_dir} → {exp_id}")
    t0 = time.time()
    ckpt = load_checkpoint_dir(ckpt_dir)
    print(
        f"  epoch={ckpt.get('epoch')} val_f1={ckpt.get('val_f1_macro')} "
        f"load_s={time.time()-t0:.1f}"
    )

    print(f"[BUILD MODEL] modalities={exp.modalities} pretrained={exp.pretrained}")
    device_t = torch.device(device)
    # Build architecture (downloads HF config/weights for structure if pretrained)
    model = ContactClassifier(cfg, exp.modalities, exp.pretrained).to(device_t)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    print(f"  load_state missing={len(missing)} unexpected={len(unexpected)}")
    if missing[:5]:
        print(f"  missing e.g. {missing[:5]}")
    params = count_params(model)

    print("[DATA] load splits + processors + loaders")
    train_df, val_df, test_df = load_splits(paths)
    processors = load_processors(exp.modalities, cfg)
    _, _val_loader, test_loader = build_loaders(
        train_df, val_df, test_df, cfg, exp.modalities, processors
    )

    max_batches = smoke if smoke > 0 else None
    print(f"[EVAL] test robot zero-shot | batches={max_batches or 'all'} | bs={batch_size}")
    t1 = time.time()
    test_res = run_eval(model, test_loader, device_t, max_batches=max_batches)
    save_eval_bundle(run_dir, "test_robot_zeroshot", test_res)
    print(f"  eval_s={time.time()-t1:.1f}")

    tm = test_res["metrics"]
    result_row = {
        "exp_id": exp.exp_id,
        "group": exp.group,
        "modality": exp.modality_label,
        "pretrained": exp.pretrained,
        "table_order": exp.table_order,
        "best_epoch": int(ckpt.get("epoch", -1)),
        "best_val_f1_macro": float(ckpt["val_f1_macro"])
        if ckpt.get("val_f1_macro") is not None
        else None,
        "test_multiclass_f1": tm["multiclass_f1_macro"],
        "test_multiclass_precision": tm["multiclass_precision_macro"],
        "test_multiclass_recall": tm["multiclass_recall_macro"],
        "test_binary_f1": tm["binary_f1"],
        "test_binary_precision": tm["binary_precision"],
        "test_binary_recall": tm["binary_recall"],
        "test_n_samples": tm["n_samples"],
        "params_trainable": params["trainable"],
        "params_total": params["total"],
        "source": "eval_from_best_dir",
        "ckpt_dir": str(ckpt_dir.name),
    }
    write_result_row(run_dir, result_row)
    print(
        f"[DONE] {exp_id} multi-F1={result_row['test_multiclass_f1']:.4f} "
        f"bin-F1={result_row['test_binary_f1']:.4f} n={result_row['test_n_samples']}"
    )
    # free memory
    del model, ckpt, test_res
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result_row


def collect_report_csv() -> pd.DataFrame:
    paths = resolve_paths(project_root=PROJECT_ROOT)
    paths.ensure()
    df, t1, t2 = build_tables(paths)
    # compact report
    keep = [
        c
        for c in [
            "exp_id",
            "group",
            "modality",
            "pretrained",
            "table_order",
            "best_epoch",
            "best_val_f1_macro",
            "test_multiclass_f1",
            "test_multiclass_precision",
            "test_multiclass_recall",
            "test_binary_f1",
            "test_binary_precision",
            "test_binary_recall",
            "test_n_samples",
            "status",
            "source",
            "ckpt_dir",
        ]
        if c in df.columns
    ]
    report = df[keep].copy() if keep else df
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUT_CSV, index=False)
    t1.to_csv(paths.output_dir / "tables" / "table_I_multiclass.csv", index=False)
    t2.to_csv(paths.output_dir / "tables" / "table_II_binary.csv", index=False)
    print(f"\n[SAVED] {OUT_CSV}")
    print(report.to_string(index=False))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--smoke", type=int, default=0, help="If >0, only N batches (debug)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-eval", action="store_true", help="Only seed + aggregate")
    ap.add_argument(
        "--only",
        type=str,
        default=None,
        help="Only one folder name e.g. best_02_audio_ast",
    )
    args = ap.parse_args()

    print(f"device={args.device} batch_size={args.batch_size} smoke={args.smoke}")
    seed_from_md()

    if not args.skip_eval:
        items = list(DIR_TO_EXP.items())
        if args.only:
            items = [(k, v) for k, v in items if k == args.only]
            if not items:
                raise SystemExit(f"Unknown --only {args.only}")

        for folder, exp_id in items:
            ckpt_dir = PROJECT_ROOT / folder
            if not ckpt_dir.is_dir():
                print(f"[MISSING DIR] {ckpt_dir}")
                continue
            # Skip eval if result already from this pipeline and not force
            out_json = RUNS / exp_id / "result_row.json"
            if out_json.is_file() and not args.force:
                existing = json.loads(out_json.read_text(encoding="utf-8"))
                if existing.get("source") == "eval_from_best_dir":
                    print(f"[SKIP] {exp_id} already has eval_from_best_dir")
                    continue
            try:
                eval_from_dir(
                    exp_id=exp_id,
                    ckpt_dir=ckpt_dir,
                    device=args.device,
                    batch_size=args.batch_size,
                    smoke=args.smoke,
                    force=args.force,
                )
            except Exception as e:
                print(f"[ERROR] {exp_id}: {type(e).__name__}: {e}")
                import traceback

                traceback.print_exc()

    collect_report_csv()


if __name__ == "__main__":
    main()
