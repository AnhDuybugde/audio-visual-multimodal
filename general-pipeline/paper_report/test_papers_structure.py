#!/usr/bin/env python3
"""Structural + numeric integrity checks for audio.tex / fusion.tex.

Drives the real manuscript sources (not re-implemented prose).
Run: python general-pipeline/paper_report/test_papers_structure.py
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIO = HERE / "audio.tex"
FUSION = HERE / "fusion.tex"
AUDIO_PDF = HERE / "audio.pdf"
FUSION_PDF = HERE / "fusion.pdf"


def _read(p: Path) -> str:
    assert p.is_file(), f"missing {p}"
    return p.read_text(encoding="utf-8")


def _pdf_reader(pdf: Path):
    if not pdf.is_file():
        return None
    try:
        from pypdf import PdfReader  # type: ignore

        return PdfReader(str(pdf))
    except Exception:
        pass
    try:
        from PyPDF2 import PdfReader  # type: ignore

        return PdfReader(str(pdf))
    except Exception:
        return None


def _pdf_pages(pdf: Path) -> int | None:
    reader = _pdf_reader(pdf)
    if reader is not None:
        return len(reader.pages)
    import subprocess

    try:
        out = subprocess.check_output(["pdfinfo", str(pdf)], text=True, errors="replace")
        m = re.search(r"Pages:\s*(\d+)", out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    if not pdf.is_file():
        return None
    raw = pdf.read_bytes()
    # Avoid matching /Type /Pages
    return len(re.findall(rb"/Type\s*/Page(?!s)\b", raw))


def _pdf_text(pdf: Path) -> str:
    """Extract full text from the shipped PDF (real path under test)."""
    reader = _pdf_reader(pdf)
    if reader is None:
        raise AssertionError(f"cannot open PDF for text extraction: {pdf}")
    parts: list[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts)


def _log_has_undefined(log_path: Path) -> list[str]:
    if not log_path.is_file():
        return [f"missing log {log_path}"]
    text = log_path.read_text(encoding="utf-8", errors="replace")
    bad: list[str] = []
    for line in text.splitlines():
        low = line.lower()
        if "undefined references" in low or "undefined citations" in low:
            bad.append(line.strip())
        if "rerun to get cross-references right" in low:
            bad.append(line.strip())
        if "citation" in low and "undefined" in low:
            bad.append(line.strip())
        if "reference" in low and "undefined" in low and "font" not in low:
            bad.append(line.strip())
    return bad


class TestPaperSources(unittest.TestCase):
    def test_audio_exists_and_springer(self):
        t = _read(AUDIO)
        self.assertIn(r"\documentclass[smallextended]{svjour3}", t)
        self.assertIn(r"\begin{abstract}", t)
        self.assertIn(r"\section{Introduction}", t)
        self.assertIn(r"\section{Dataset and domain shift}", t)
        self.assertIn(r"\section{Method}", t)
        self.assertIn(r"\section{Experiments}", t)
        self.assertIn(r"\section{Conclusion}", t)

    def test_audio_domain_shift_and_limits(self):
        t = _read(AUDIO)
        self.assertRegex(t, r"hand.*robot|robot.*hand")
        self.assertIn("DANN", t)
        self.assertIn("CDAN", t)
        self.assertRegex(t, r"tăng cường|augmentation", re.I)

    def test_audio_features_fft_stft_mfcc(self):
        t = _read(AUDIO)
        for token in ("FFT", "STFT", "MFCC"):
            self.assertIn(token, t)

    def test_audio_data_table_numbers(self):
        t = _read(AUDIO)
        # user-provided split statistics must appear
        self.assertIn("10\\,676", t)
        self.assertIn("1\\,964", t)
        self.assertTrue("2\\,218" in t or "2\\,219" in t)
        self.assertIn("264", t)
        self.assertIn("5{,}436", t)

    def test_audio_baselines_ast_clap(self):
        t = _read(AUDIO)
        self.assertIn("AST", t)
        self.assertIn("CLAP", t)
        self.assertIn("0{,}749", t)  # locked symmetric audio-only macro (~0.7487)
        self.assertIn("0{,}52", t)  # Spears AST
        self.assertIn("0{,}35", t)  # Spears CLAP
        # classical feature visuals + pipeline slot
        self.assertIn("fig_features_classical", t)
        self.assertIn("fig_pipeline_placeholder", t)
        self.assertTrue((HERE / "figures" / "fig_features_classical.png").is_file())

    def test_audio_vietnamese_body(self):
        t = _read(AUDIO)
        self.assertTrue(any(w in t for w in ("Phân loại", "dịch chuyển", "âm thanh", "robot")))

    def test_fusion_exists_and_springer(self):
        t = _read(FUSION)
        self.assertIn(r"\documentclass[smallextended]{svjour3}", t)
        self.assertIn(r"\begin{abstract}", t)
        self.assertIn("equal-contact", t)
        self.assertIn("single-frame", t)

    def test_fusion_from_audio_weakness(self):
        t = _read(FUSION)
        # self-contained baseline section (not assuming a published companion paper)
        self.assertIn(r"\section{Audio-only baseline under the same protocol}", t)
        self.assertRegex(t, r"material|leaf|trunk|twig")
        self.assertIn("0{,}749", t)

    def test_fusion_image_exemplars_and_split(self):
        t = _read(FUSION)
        self.assertIn("fig_ambient_contact_pairs", t)
        self.assertIn("fig_pipeline_fusion_placeholder", t)
        self.assertIn("10\\,676", t)
        self.assertIn("1\\,964", t)
        self.assertIn("8{,}402", t)
        self.assertTrue((HERE / "figures" / "fig_ambient_contact_pairs.jpg").is_file())

    def test_fusion_results_traceable(self):
        t = _read(FUSION)
        self.assertIn("0{,}810", t)
        self.assertIn("0{,}749", t)
        self.assertIn("0{,}990", t)
        self.assertIn("0{,}510", t)  # fair soft disclosure

    def test_fusion_equal_contact_explained_before_abbrev(self):
        t = _read(FUSION)
        # policy paragraph should appear before residual equation heavy jargon
        i_policy = t.find("Contact $\\succ$ non-contact")
        i_residual = t.find("Residual")
        self.assertGreater(i_policy, 0)
        self.assertGreater(i_residual, i_policy)

    def test_not_memory_md_blog(self):
        for p in (AUDIO, FUSION):
            t = _read(p)
            self.assertNotIn("memory.md", t)
            # avoid ablation wall of many bar-chart includes (pipeline slot counts)
            figs = re.findall(r"includegraphics[^{]*\{([^}]+)\}", t)
            self.assertLessEqual(len(figs), 5, f"too many figures in {p.name}: {figs}")

    def test_pdf_page_budget(self):
        for pdf in (AUDIO_PDF, FUSION_PDF):
            pages = _pdf_pages(pdf)
            self.assertIsNotNone(pages, f"missing compiled pdf {pdf}")
            self.assertGreaterEqual(pages, 1)
            self.assertLessEqual(pages, 10, f"{pdf.name} has {pages} pages")

    def test_pdf_citations_and_xrefs_resolved(self):
        """Shipped PDFs must not contain unresolved LaTeX markers after multi-pass build."""
        for pdf in (AUDIO_PDF, FUSION_PDF):
            text = _pdf_text(pdf)
            self.assertNotIn("[?]", text, f"{pdf.name} still has unresolved citations [?]")
            self.assertNotIn("??", text, f"{pdf.name} still has unresolved cross-refs ??")
            # Positive evidence: at least one numeric citation like [1]
            self.assertRegex(text, r"\[\d+\]", f"{pdf.name} has no numeric citations")
            # Vietnamese table/figure refs should resolve (Bảng 1 / Hình 1), not Bảng ??
            has_table = re.search(r"Bảng\s+\d+", text) is not None
            has_fig = re.search(r"Hình\s+\d+", text) is not None
            self.assertTrue(
                has_table or has_fig,
                f"{pdf.name} missing resolved Bảng/Hình numbers (got unresolved?)",
            )

    def test_build_logs_no_undefined_refs(self):
        """Prefer local .log next to PDF (xelatex multi-pass); fail if undefined remain."""
        for name in ("audio", "fusion"):
            log = HERE / f"{name}.log"
            bad = _log_has_undefined(log)
            self.assertEqual(bad, [], f"{name}.log still reports undefined refs: {bad[:5]}")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
