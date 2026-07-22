"""
Eval-only for paper reimplement: load best.pt → write result_row → aggregate tables.

Usage (from project root, after putting checkpoints in place):

  # 1) Put each best.pt under the matching run dir:
  #    output/paper_impl/runs/<exp_id>/best.pt
  #
  # 2) Seed known result rows from result_rows_all.md (optional, default on):
  python scripts/eval_paper_best_pt.py --seed-from-md

  # 3) Run inference for every missing exp that has best.pt:
  python scripts/eval_paper_best_pt.py --eval-missing

  # 4) Or one shot:
  python scripts/eval_paper_best_pt.py --all

Expected exp_ids:
  image_vit_scratch / image_vit_pretrained
  audio_ast_scratch / audio_ast_pretrained
  audio_clap_scratch / audio_clap_pretrained
  audio_dual_scratch / audio_dual_pretrained
  av_dual_scratch / av_dual_pretrained
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paper.aggregate import build_tables  # noqa: E402
from src.paper.experiments import EXPERIMENTS, get_experiment  # noqa: E402
from src.paper.protocol import PaperConfig, resolve_paths  # noqa: E402

OUTPUT = PROJECT_ROOT / "output" / "paper_impl"
RUNS = OUTPUT / "runs"
MD_DEFAULT = OUTPUT / "result_rows_all.md"


def parse_result_rows_md(md_path: Path) -> list[dict]:
    """Extract JSON objects from a markdown/text dump of result_row blobs."""
    text = md_path.read_text(encoding="utf-8")
    rows: list[dict] = []
    # Match balanced-ish JSON objects starting with "exp_id"
    for m in re.finditer(r"\{[^{}]*\"exp_id\"[^{}]*\}", text, flags=re.DOTALL):
        blob = m.group(0)
        try:
            rows.append(json.loads(blob))
        except json.JSONDecodeError:
            # try a looser block: from this { to matching }
            pass
    if rows:
        return rows
    # Fallback: split on blank lines and parse each {...}
    chunks = re.split(r"\n\s*\n", text)
    for ch in chunks:
        ch = ch.strip()
        if not ch.startswith("{"):
            continue
        try:
            rows.append(json.loads(ch))
        except json.JSONDecodeError:
            continue
    return rows


def write_result_row(run_dir: Path, row: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result_row.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8"
    )
    pd.DataFrame([row]).to_csv(run_dir / "result_row.csv", index=False)


def seed_from_md(md_path: Path, overwrite: bool = False) -> int:
    if not md_path.is_file():
        print(f"[WARN] MD not found: {md_path}")
        return 0
    rows = parse_result_rows_md(md_path)
    n = 0
    for row in rows:
        exp_id = row.get("exp_id")
        if not exp_id:
            continue
        run_dir = RUNS / exp_id
        out_json = run_dir / "result_row.json"
        if out_json.is_file() and not overwrite:
            print(f"[SKIP seed] {exp_id} already has result_row.json")
            continue
        write_result_row(run_dir, row)
        print(f"[SEED] {exp_id} → {out_json}")
        n += 1
    print(f"Seeded {n} rows from {md_path}")
    return n


def status_report() -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        run_dir = RUNS / exp.exp_id
        has_row = (run_dir / "result_row.json").is_file() or (
            run_dir / "result_row.csv"
        ).is_file()
        has_ckpt = (run_dir / "best.pt").is_file()
        metric = None
        if (run_dir / "result_row.json").is_file():
            data = json.loads((run_dir / "result_row.json").read_text(encoding="utf-8"))
            metric = data.get("test_multiclass_f1")
        rows.append(
            {
                "exp_id": exp.exp_id,
                "has_result_row": has_row,
                "has_best_pt": has_ckpt,
                "test_multiclass_f1": metric,
                "action": (
                    "ok"
                    if has_row
                    else ("eval" if has_ckpt else "need_best.pt")
                ),
            }
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


def eval_one(exp_id: str, device: str | None = None, force: bool = False) -> dict:
    """Load best.pt and run robot zero-shot test eval → result_row."""
    import torch

    from src.paper.dataset import build_loaders, load_processors
    from src.paper.metrics import run_eval, save_eval_bundle
    from src.paper.models import ContactClassifier, count_params
    from src.paper.splits import load_splits
    from src.paper.train_loop import run_dir_for

    exp = get_experiment(exp_id)
    paths = resolve_paths(project_root=PROJECT_ROOT)
    paths.ensure()

    cfg_path = paths.output_dir / "shared_config.json"
    if cfg_path.is_file():
        cfg = PaperConfig(**json.loads(cfg_path.read_text(encoding="utf-8")))
    else:
        cfg = PaperConfig()
    cfg.num_workers = 0
    if device:
        cfg.device = device
    elif torch.cuda.is_available():
        cfg.device = "cuda"
    else:
        cfg.device = "cpu"

    run_dir = run_dir_for(paths, exp)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {ckpt_path}\n"
            f"Put best.pt for '{exp_id}' at that path."
        )

    out_json = run_dir / "result_row.json"
    if out_json.is_file() and not force:
        print(f"[SKIP eval] {exp_id} already has result_row (use --force to re-eval)")
        return json.loads(out_json.read_text(encoding="utf-8"))

    print(f"[EVAL] {exp_id} | device={cfg.device} | ckpt={ckpt_path}")
    train_df, val_df, test_df = load_splits(paths)
    processors = load_processors(exp.modalities, cfg)
    _, val_loader, test_loader = build_loaders(
        train_df, val_df, test_df, cfg, exp.modalities, processors
    )

    device_t = torch.device(cfg.device)
    model = ContactClassifier(cfg, exp.modalities, exp.pretrained).to(device_t)
    ckpt = torch.load(ckpt_path, map_location=device_t)
    state = ckpt.get("model_state", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] missing keys: {len(missing)} e.g. {missing[:5]}")
    if unexpected:
        print(f"  [warn] unexpected keys: {len(unexpected)} e.g. {unexpected[:5]}")

    params = count_params(model)
    max_batches = cfg.run_smoke_batches or None
    if max_batches == 0:
        max_batches = None

    test_res = run_eval(model, test_loader, device_t, max_batches=max_batches)
    save_eval_bundle(run_dir, "test_robot_zeroshot", test_res)
    val_final = run_eval(model, val_loader, device_t, max_batches=max_batches)
    save_eval_bundle(run_dir, "val_final", val_final)

    tm = test_res["metrics"]
    best_epoch = int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) else -1
    best_val_f1 = (
        float(ckpt["val_f1_macro"])
        if isinstance(ckpt, dict) and "val_f1_macro" in ckpt
        else None
    )

    result_row = {
        "exp_id": exp.exp_id,
        "group": exp.group,
        "modality": exp.modality_label,
        "pretrained": exp.pretrained,
        "table_order": exp.table_order,
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val_f1,
        "test_multiclass_f1": tm["multiclass_f1_macro"],
        "test_multiclass_precision": tm["multiclass_precision_macro"],
        "test_multiclass_recall": tm["multiclass_recall_macro"],
        "test_binary_f1": tm["binary_f1"],
        "test_binary_precision": tm["binary_precision"],
        "test_binary_recall": tm["binary_recall"],
        "test_n_samples": tm["n_samples"],
        "params_trainable": params["trainable"],
        "params_total": params["total"],
        "source": "eval_from_best_pt",
    }
    write_result_row(run_dir, result_row)
    with (run_dir / "param_stats.json").open("w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)
    print(
        f"[DONE] {exp_id} test macro-F1={result_row['test_multiclass_f1']:.4f} "
        f"bin-F1={result_row['test_binary_f1']:.4f}"
    )
    return result_row


def eval_missing(device: str | None = None, force: bool = False) -> list[dict]:
    results = []
    for exp in EXPERIMENTS:
        run_dir = RUNS / exp.exp_id
        has_row = (run_dir / "result_row.json").is_file()
        has_ckpt = (run_dir / "best.pt").is_file()
        if has_row and not force:
            print(f"[OK] {exp.exp_id} already has result_row")
            continue
        if not has_ckpt:
            print(f"[NEED] {exp.exp_id}: place best.pt at {run_dir / 'best.pt'}")
            continue
        results.append(eval_one(exp.exp_id, device=device, force=force))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Eval paper best.pt + aggregate tables")
    ap.add_argument(
        "--seed-from-md",
        action="store_true",
        help=f"Write result_row from {MD_DEFAULT.name} into runs/*/",
    )
    ap.add_argument(
        "--md",
        type=Path,
        default=MD_DEFAULT,
        help="Path to result_rows dump (.md with JSON blobs)",
    )
    ap.add_argument(
        "--overwrite-seed",
        action="store_true",
        help="Overwrite existing result_row when seeding from md",
    )
    ap.add_argument(
        "--status",
        action="store_true",
        help="Show which exp have result_row / best.pt",
    )
    ap.add_argument(
        "--eval-missing",
        action="store_true",
        help="Run test inference for missing result_row when best.pt exists",
    )
    ap.add_argument(
        "--exp",
        type=str,
        default=None,
        help="Eval a single exp_id (requires runs/<exp_id>/best.pt)",
    )
    ap.add_argument("--force", action="store_true", help="Re-eval even if result_row exists")
    ap.add_argument("--device", type=str, default=None, help="cuda | cpu")
    ap.add_argument(
        "--aggregate",
        action="store_true",
        help="Build table_I_multiclass.csv / table_II_binary.csv",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="seed-from-md + eval-missing + aggregate",
    )
    args = ap.parse_args()

    if not any(
        [
            args.seed_from_md,
            args.status,
            args.eval_missing,
            args.exp,
            args.aggregate,
            args.all,
        ]
    ):
        args.status = True

    if args.all:
        args.seed_from_md = True
        args.eval_missing = True
        args.aggregate = True

    RUNS.mkdir(parents=True, exist_ok=True)

    if args.seed_from_md:
        seed_from_md(args.md, overwrite=args.overwrite_seed)

    if args.status or args.all:
        print("\n=== Status ===")
        status_report()

    if args.exp:
        eval_one(args.exp, device=args.device, force=args.force)

    if args.eval_missing:
        eval_missing(device=args.device, force=args.force)

    if args.aggregate:
        paths = resolve_paths(project_root=PROJECT_ROOT)
        paths.ensure()
        df, t1, t2 = build_tables(paths)
        print("\n=== Table I (multiclass) ===")
        print(t1.to_string(index=False))
        print("\n=== Table II (binary) ===")
        print(t2.to_string(index=False))
        print(f"\nSaved under {paths.output_dir / 'tables'}")


if __name__ == "__main__":
    main()
