from __future__ import annotations

from rag_papers.profiling import extraction_eval as ev

OUTLINE = ["1 Introduction", "2 Related Work", "3 Method", "A Proofs"]


def test_norm_heading_strips_numbering_and_ligatures() -> None:
    assert ev.norm_heading("3.1 Speciﬁcation Gaming") == "specification gaming"
    assert ev.norm_heading("A.2 Proofs") == "proofs"


def test_heading_metrics_markdown_and_order() -> None:
    md = "# Title\n## 1 Introduction\ntext\n## **2 Related Work**\nx\n### 3 Method\n## A Proofs\n"
    m = ev.heading_metrics(OUTLINE, md, markdown=True)
    assert m == {
        "outline_titles": 4,
        "heading_text_recall": 1.0,
        "heading_markup_recall": 1.0,
        "heading_order_ok": 1.0,
    }


def test_heading_metrics_detects_missing_and_misordered() -> None:
    text = "Method\nstuff\nIntroduction\nmore"
    m = ev.heading_metrics(OUTLINE, text, markdown=False)
    assert m["heading_text_recall"] == 0.5
    assert m["heading_markup_recall"] is None
    assert m["heading_order_ok"] == 0.0


def test_heading_metrics_without_outline() -> None:
    assert ev.heading_metrics([], "x", markdown=True)["heading_text_recall"] is None


def test_markdown_table_count() -> None:
    md = "|a|b|\n|---|---|\n|1|2|\n\ntext\n| c |\n|:--|\n| 3 |\n|not a table|\n"
    assert ev.markdown_table_count(md) == 2


def test_fragmentation_and_word_ratio() -> None:
    assert ev.single_char_line_ratio("a\nb\nc\nword line") == 0.75
    assert ev.plausible_word_ratio("the model works") == 1.0
    assert ev.plausible_word_ratio("t h e m o d e l") < 0.5


def test_margin_noise_and_references() -> None:
    out = "Body\n12\nPreprint. Under review.\nBody\n13\n"
    assert ev.margin_noise_lines(out, ["#", "preprint. under review."]) == 3
    refs = "Intro 2019\n## References\n[1] A. 2020.\n[2] B. 2021a.\n"
    assert ev.references_year_mentions(refs) == 2
    assert ev.references_year_mentions("no bibliography here 2020") == 0


def test_evaluate_counts_formula_placeholders() -> None:
    out = f"x {ev.FORMULA_PLACEHOLDER} y {ev.FORMULA_PLACEHOLDER}"
    r = ev.evaluate(out, markdown=True, outline_titles=[], repeating_patterns=[])
    assert r["formula_placeholders"] == 2


def test_column_order_score() -> None:
    ref = ["left column first para", "left column second para", "right column para"]
    good = "Left column first para ... left column second para ... right column para"
    bad = "left column first para right column para left column second para"
    assert ev.column_order_score(ref, good) == {
        "column_snippets": 3,
        "column_snippet_recall": 1.0,
        "column_order_ok": 1.0,
    }
    assert ev.column_order_score(ref, bad)["column_order_ok"] == 0.5
    assert ev.column_order_score([], "x")["column_order_ok"] is None
