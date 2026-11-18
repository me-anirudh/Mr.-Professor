"""Metadata provenance and chunking on synthetic papers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from rag_papers.ingest.chunk import TokenCounter, chunk_document, split_sentences
from rag_papers.ingest.config import ChunkConfig
from rag_papers.ingest.metadata import extract_metadata, load_registry
from test_ingest_processing import BODY, _paper, _run

REGISTRY = {
    "title": "A Synthetic Study",
    "authors": ["Ada Example"],
    "abstract": "Registry.",
    "published": "2024-01-02T00:00:00Z",
    "doi": None,
    "journal_ref": None,
    "primary_category": "cs.LG",
    "categories": ["cs.LG"],
    "latest_version": 3,
    "comment": "Accepted at NeurIPS 2024 workshop",
}


@pytest.fixture(scope="module")
def counter() -> TokenCounter:
    return TokenCounter("BAAI/bge-small-en-v1.5")


@pytest.fixture()
def doc(tmp_path: Path):
    (tmp_path / "2401.00001").mkdir()
    d, _, _ = _run(_paper(tmp_path / "2401.00001" / "paper.pdf"))
    return d


def _values(meta, field):
    return {(m.source, str(m.value)) for m in meta if m.field == field}


def test_metadata_with_registry_has_provenance(doc) -> None:
    meta = extract_metadata(doc, REGISTRY)
    assert ("arxiv_registry", "A Synthetic Study") in _values(meta, "title")
    assert ("pdf_text", "A Synthetic Study") in _values(meta, "title")
    assert ("arxiv_registry", "2024") in _values(meta, "year")
    assert ("derived", "2024") in _values(meta, "year")  # from arXiv ID 24xx
    assert ("derived", "NeurIPS 2024 (workshop)") in _values(meta, "venue")
    assert any(m.field == "abstract" and m.source == "pdf_text" for m in meta)
    assert ("derived", "2401.00001/paper.pdf") in _values(meta, "original_filename")
    assert not any(m.field == "publisher" for m in meta)  # never guessed
    assert all(m.confidence in {"verified", "high", "medium", "low"} for m in meta)
    keys = [(m.field, m.source) for m in meta]
    assert len(keys) == len(set(keys))  # one value per (field, source): matches the PK


def test_metadata_without_registry_records_missing(doc) -> None:
    meta = extract_metadata(doc, None)
    assert not any(m.source == "arxiv_registry" for m in meta)
    assert not any(m.field == "authors" for m in meta)  # no source -> missing, not invented
    assert any(m.field == "title" and m.source == "pdf_text" for m in meta)


def test_load_registry_prefers_cache_and_respects_offline(tmp_path: Path, monkeypatch) -> None:
    from rag_papers.profiling import arxiv_meta

    called = []
    monkeypatch.setattr(arxiv_meta, "fetch_all", lambda ids, cache: called.append(ids) or {})
    assert load_registry(["2401.00001"], tmp_path, offline=True) == {}
    assert called == []
    load_registry(["2401.00001"], tmp_path, offline=False)
    assert called == [["2401.00001"]]


def test_split_sentences_keeps_abbreviations() -> None:
    text = "We use RLHF, e.g. PPO. Results in Fig. 3 hold. Next sentence (see Eq. 2) ends."
    assert split_sentences(text) == [
        "We use RLHF, e.g. PPO.",
        "Results in Fig. 3 hold.",
        "Next sentence (see Eq. 2) ends.",
    ]


def test_chunks_respect_sections_types_and_provenance(doc, counter) -> None:
    stats = chunk_document(doc, ChunkConfig(), counter)
    assert stats["over_max"] == 0 and stats["tokenizer"] == "BAAI/bge-small-en-v1.5"
    children = [c for c in doc.chunks if c.chunk_type != "parent"]
    parents = {c.ordinal: c for c in doc.chunks if c.chunk_type == "parent"}
    by_ord = {b.doc_ordinal: b for b in doc.blocks}
    for c in children:
        assert c.parent_ordinal in parents
        p = parents[c.parent_ordinal]
        assert p.section_index == c.section_index  # never crosses a section
        blocks = [by_ord[o] for o in c.metadata["block_ordinals"]]
        assert {b.section_index for b in blocks} == {c.section_index}
        assert c.page_start == min(b.page_number for b in blocks)
        assert c.page_end == max(b.page_number for b in blocks)
        assert c.block_start == min(c.metadata["block_ordinals"])
        for b in blocks:  # every source block's normalised text is in the chunk
            assert b.text in c.text
    types = {c.chunk_type for c in children}
    assert {"abstract", "body", "table", "figure_caption", "reference", "appendix"} <= types
    table = next(c for c in children if c.chunk_type == "table")
    assert table.text.startswith("Table 1:") and "cell 21" in table.text  # caption kept with it
    margin_ords = {b.doc_ordinal for b in doc.blocks if b.block_type == "margin"}
    assert not any(set(c.metadata["block_ordinals"]) & margin_ords for c in doc.chunks)


def test_long_paragraph_split_with_overlap(doc, counter) -> None:
    sec = next(s for s in doc.sections if s.heading == "2 Method")
    target = next(b for b in doc.blocks if b.section_index == sec.index and b.text == BODY)
    sentences = [
        f"Sentence number {i} explains how the reward model is exploited." for i in range(60)
    ]
    target.text = " ".join(sentences)
    cfg = replace(ChunkConfig(), target_tokens=120, max_tokens=160, overlap_sentences=1)
    chunk_document(doc, cfg, counter)
    parts = [
        c
        for c in doc.chunks
        if c.section_index == sec.index
        and c.chunk_type == "body"
        and c.metadata.get("split_parts", 1) > 1
    ]
    assert len(parts) >= 3 and all(c.token_count <= 160 for c in parts)
    by_ord = {b.doc_ordinal: b for b in doc.blocks}
    for c in doc.chunks:  # a block whose text is not wholly here must be marked partial
        if c.chunk_type == "parent":
            continue
        for o in c.metadata["block_ordinals"]:
            if by_ord[o].text not in c.text:
                assert o in c.metadata.get("partial_blocks", []), (c.ordinal, o)
    assert any(target.doc_ordinal in c.metadata.get("partial_blocks", []) for c in parts)
    for a, b in zip(parts, parts[1:], strict=False):  # 1 sentence of overlap
        assert a.text.split(". ")[-1].rstrip(".") in b.text


def test_chunking_is_deterministic(doc, counter) -> None:
    chunk_document(doc, ChunkConfig(), counter)
    first = [(c.chunk_type, c.text, c.parent_ordinal) for c in doc.chunks]
    chunk_document(doc, ChunkConfig(), counter)
    assert first == [(c.chunk_type, c.text, c.parent_ordinal) for c in doc.chunks]


def test_pack_words_exact_limit(counter) -> None:
    from rag_papers.ingest.chunk import pack_words

    text = " ".join([r"x_{t+1}=\sigma(Wh_t)"] * 300 + ["a" * 900])  # math + one huge token
    pieces = pack_words(text, 100, counter)
    assert all(counter(p) <= 100 for p in pieces)
    assert "".join(pieces).replace(" ", "") == text.replace(" ", "")  # nothing lost


def test_no_chunk_exceeds_max_tokens(doc, counter) -> None:
    sec = next(s for s in doc.sections if s.heading == "2 Method")
    target = next(b for b in doc.blocks if b.section_index == sec.index and b.text == BODY)
    target.text = " ".join(["L(θ)=E[log σ(β(r_w−r_l))]"] * 400)  # one 'sentence', math-dense
    stats = chunk_document(doc, ChunkConfig(), counter)
    assert stats["over_max"] == 0
    assert all(
        c.token_count <= ChunkConfig().max_tokens for c in doc.chunks if c.chunk_type != "parent"
    )


def test_small_tail_merge_keeps_partial_blocks(doc, counter) -> None:
    """A tiny paragraph after a split one is merged into the previous chunk; the rebuilt chunk
    must still record that the split paragraph is only partly included."""
    from rag_papers.ingest.models import Block

    sec = next(s for s in doc.sections if s.heading == "3 Conclusion")
    target = next(b for b in doc.blocks if b.section_index == sec.index and b.text == BODY)
    tiny = Block(
        target.page_number, "Done.", doc_ordinal=max(b.doc_ordinal for b in doc.blocks) + 1
    )
    tiny.text, tiny.section_index = "Done.", sec.index
    doc.blocks.insert(doc.blocks.index(target) + 1, tiny)
    cfg = replace(ChunkConfig(), target_tokens=120, max_tokens=160, min_tokens=20)
    exercised = False
    for n in range(30, 50):  # some lengths leave the last split piece full, forcing the merge
        target.text = " ".join(
            f"Sentence {i} explains how rewards are exploited." for i in range(n)
        )
        stats = chunk_document(doc, cfg, counter)
        holder = next(c for c in doc.chunks if c.chunk_type != "parent" and "Done." in c.text)
        assert tiny.doc_ordinal in holder.metadata["block_ordinals"]
        if target.doc_ordinal in holder.metadata["block_ordinals"]:
            assert target.doc_ordinal in holder.metadata["partial_blocks"]
            exercised |= stats["merged_small"] > 0
    assert exercised
