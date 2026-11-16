from __future__ import annotations

from rag_papers.profiling import domain
from rag_papers.profiling import duplicates as dup

BASE = " ".join(f"word{i} topic{i % 7} sentence{i % 11}" for i in range(400))


def _profile(**over) -> dict:
    p = {
        "references_section_found": True,
        "academic_structure": True,
        "pages": 20,
        "fragmented_pages": 0,
        "structured_text_loss_pages": 0,
        "garbage_ratio": 0.0,
        "plausible_word_ratio": 0.93,
        "image_only_pages": 0,
        "mupdf_warnings": [],
        "arxiv_stamp_found": True,
        "arxiv_stamp_version": 2,
    }
    p.update(over)
    return p


def test_shingle_jaccard_identical_partial_disjoint() -> None:
    a = dup.shingles(BASE)
    assert dup.jaccard(a, a) == (1.0, 1.0)
    half = dup.shingles(" ".join(BASE.split()[:600]))
    jac, cont = dup.jaccard(a, half)
    assert cont == 1.0 and 0.4 < jac < 0.6
    other = dup.shingles(" ".join(f"zz{i}" for i in range(300)))
    assert dup.jaccard(a, other) == (0.0, 0.0)


def test_shingles_ignore_page_markers_and_case() -> None:
    t = "Alpha beta gamma delta epsilon zeta eta"
    assert (
        dup.shingles(t) == dup.shingles("<<<PAGE 1>>>\nALPHA beta, gamma delta epsilon zeta eta")
    ).all()


def test_pairwise_near_duplicates_by_text_and_title() -> None:
    texts = {"a": BASE, "b": BASE + " extra words appended here", "c": "unrelated " * 50}
    titles = {"a": "Paper One", "b": "Totally Different", "c": "Paper One!"}
    pairs = dup.pairwise_near_duplicates(texts, titles)
    keyed = {(p["a"], p["b"]): p for p in pairs}
    assert keyed[("a", "b")]["containment"] > 0.95
    assert keyed[("a", "c")]["title_similarity"] >= 0.8
    assert ("b", "c") not in keyed


def test_quality_flags() -> None:
    assert dup.quality_flags(_profile(), {"latest_version": 2}) == []
    flags = dup.quality_flags(
        _profile(
            references_section_found=False,
            fragmented_pages=5,
            arxiv_stamp_version=1,
            mupdf_warnings=["premature end of data in flate filter"],
        ),
        {"latest_version": 3},
    )
    joined = " | ".join(flags)
    assert "no bibliography" in joined and "glyph-by-glyph" in joined
    assert "older version v1 (arXiv latest v3)" in joined and "truncated" in joined


def test_boilerplate_report_detects_shared_template() -> None:
    template = (
        "do the main claims made in the abstract and introduction accurately reflect "
        "the paper contributions and scope answer yes justification " * 3
    )
    texts = {f"d{i}": f"unique{i} " * 60 + template for i in range(5)}
    texts["solo"] = "solo text " * 80
    r = dup.boilerplate_report(texts)
    assert r["known_templates"]["NeurIPS paper checklist"] == ["d0", "d1", "d2", "d3", "d4"]
    assert r["shared_ratio_by_doc"]["d0"] > 0.1
    assert r["shared_ratio_by_doc"]["solo"] == 0.0


def test_body_before_references_cuts_last_bibliography() -> None:
    t = "intro\nReferences\nnot really\nbody\n7 References\n[1] A. 2020."
    assert domain.body_before_references(t).rstrip().endswith("body")
    assert domain.body_before_references("no refs") == "no refs"


def test_doc_frequency_counts_documents_not_mentions() -> None:
    texts = {
        "a": "We use RLHF. RLHF again.",
        "b": "reinforcement learning from human feedback",
        "c": "nothing",
    }
    rows = {r["term"]: r for r in domain.doc_frequency(texts, {"RLHF": domain.METHODS["RLHF"]})}
    assert rows["RLHF"]["documents"] == 2


def test_cluster_is_deterministic() -> None:
    topics = [
        ("reward hacking policy reward model", 8),
        ("jailbreak prompt harmful attack", 8),
        ("sparse autoencoder feature interpretability", 8),
    ]
    texts, titles, n = {}, {}, 0
    for words, count in topics:
        for j in range(count):
            texts[f"d{n}"] = f"{words} " * 30 + f" filler{j} common text shared"
            titles[f"d{n}"] = words
            n += 1
    r1 = domain.cluster(texts, titles, k_range=range(2, 5))
    r2 = domain.cluster(texts, titles, k_range=range(2, 5))
    assert r1 == r2
    assert r1["chosen_k"] == 3
    assert sorted(c["size"] for c in r1["clusters"]) == [8, 8, 8]
