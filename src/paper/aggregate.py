"""Build Table I / II from all run result_row.json files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .experiments import EXPERIMENTS, PAPER_TABLE_I, PAPER_TABLE_II
from .protocol import Paths


def collect_results(paths: Paths) -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        p = paths.runs_dir / exp.exp_id / "result_row.json"
        if p.is_file():
            with p.open(encoding="utf-8") as f:
                rows.append(json.load(f))
        else:
            rows.append(
                {
                    "exp_id": exp.exp_id,
                    "group": exp.group,
                    "modality": exp.modality_label,
                    "pretrained": exp.pretrained,
                    "table_order": exp.table_order,
                    "status": "MISSING",
                    "test_multiclass_f1": None,
                    "test_multiclass_precision": None,
                    "test_multiclass_recall": None,
                    "test_binary_f1": None,
                    "test_binary_precision": None,
                    "test_binary_recall": None,
                }
            )
    df = pd.DataFrame(rows).sort_values("table_order")
    return df


def build_tables(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths.ensure()
    df = collect_results(paths)
    df.to_csv(paths.output_dir / "tables" / "all_runs_raw.csv", index=False)

    # Table I style
    t1 = pd.DataFrame(
        [
            {
                "Modality": r["modality"],
                "Pre-trained?": "✓" if r["pretrained"] else "✗",
                "F-1": r.get("test_multiclass_f1"),
                "Precision": r.get("test_multiclass_precision"),
                "Recall": r.get("test_multiclass_recall"),
                "Paper_F-1": PAPER_TABLE_I[(r["modality"], r["pretrained"])]["f1"],
                "Paper_Precision": PAPER_TABLE_I[(r["modality"], r["pretrained"])][
                    "precision"
                ],
                "Paper_Recall": PAPER_TABLE_I[(r["modality"], r["pretrained"])]["recall"],
                "exp_id": r["exp_id"],
                "status": r.get("status", "OK"),
            }
            for _, r in df.iterrows()
        ]
    )
    t1.to_csv(paths.output_dir / "tables" / "table_I_multiclass.csv", index=False)

    t2 = pd.DataFrame(
        [
            {
                "Modality": r["modality"],
                "Pre-trained?": "✓" if r["pretrained"] else "✗",
                "F-1": r.get("test_binary_f1"),
                "Precision": r.get("test_binary_precision"),
                "Recall": r.get("test_binary_recall"),
                "Paper_F-1": PAPER_TABLE_II[(r["modality"], r["pretrained"])]["f1"],
                "Paper_Precision": PAPER_TABLE_II[(r["modality"], r["pretrained"])][
                    "precision"
                ],
                "Paper_Recall": PAPER_TABLE_II[(r["modality"], r["pretrained"])][
                    "recall"
                ],
                "exp_id": r["exp_id"],
                "status": r.get("status", "OK"),
            }
            for _, r in df.iterrows()
        ]
    )
    t2.to_csv(paths.output_dir / "tables" / "table_II_binary.csv", index=False)

    # markdown for report (avoid tabulate dependency)
    def _md_table(frame: pd.DataFrame) -> str:
        if frame is None or frame.empty:
            return "_(empty)_"
        return "```\n" + frame.to_string(index=False) + "\n```"

    md_path = paths.output_dir / "tables" / "tables_report.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("### Table I: MULTICLASS (ours vs paper)\n\n")
        f.write(_md_table(t1))
        f.write("\n\n### Table II: BINARY (ours vs paper)\n\n")
        f.write(_md_table(t2))
        f.write("\n")

    return df, t1, t2
