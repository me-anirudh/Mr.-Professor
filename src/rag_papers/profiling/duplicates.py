"""Near-duplicate, version and quality-outlier analysis. Nothing is deleted or modified."""

from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata

import numpy as np

SHINGLE = 5


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"<<<PAGE \d+>>>", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def shingles(text: str, k: int = SHINGLE) -> np.ndarray:
    """Sorted unique 64-bit hashes of word k-grams (deterministic across runs)."""
    words = normalize_text(text).split()
    grams = {" ".join(words[i : i + k]) for i in range(max(0, len(words) - k + 1))}
    hashes = [
        int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") for g in grams
    ]
    return np.unique(np.array(hashes, dtype=np.uint64))


def jaccard(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(Jaccard, containment of the smaller set in the larger)."""
    if a.size == 0 or b.size == 0:
        return 0.0, 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / (a.size + b.size - inter), inter / min(a.size, b.size)


def title_similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def pairwise_near_duplicates(
    texts: dict[str, str],
    titles: dict[str, str],
    text_threshold: float = 0.3,
    title_threshold: float = 0.8,
) -> list[dict]:
    """All pairs whose text overlap or title similarity exceeds a threshold."""
    ids = sorted(texts)
    sh = {i: shingles(texts[i]) for i in ids}
    pairs = []
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            a, b = ids[x], ids[y]
            jac, cont = jaccard(sh[a], sh[b])
            tsim = title_similarity(titles.get(a, ""), titles.get(b, ""))
            if cont >= text_threshold or tsim >= title_threshold:
                pairs.append(
                    {
                        "a": a,
                        "b": b,
                        "jaccard": round(jac, 4),
                        "containment": round(cont, 4),
                        "title_similarity": round(tsim, 3),
                    }
                )
    return sorted(pairs, key=lambda p: (-p["containment"], -p["title_similarity"]))


def max_overlap_per_doc(texts: dict[str, str]) -> dict[str, dict]:
    """For every document, its most-overlapping other document (for the report histogram)."""
    ids = sorted(texts)
    sh = {i: shingles(texts[i]) for i in ids}
    best: dict[str, dict] = {i: {"other": None, "containment": 0.0, "jaccard": 0.0} for i in ids}
    for x in range(len(ids)):
        for y in range(x + 1, len(ids)):
            jac, cont = jaccard(sh[ids[x]], sh[ids[y]])
            for me, other in ((ids[x], ids[y]), (ids[y], ids[x])):
                if cont > best[me]["containment"]:
                    best[me] = {
                        "other": other,
                        "containment": round(cont, 4),
                        "jaccard": round(jac, 4),
                    }
    return best


def quality_flags(profile: dict, registry: dict | None) -> list[str]:
    """Reasons a document may be incomplete, outdated or poorly extracted."""
    flags = []
    if not profile["references_section_found"]:
        flags.append("no bibliography heading detected")
    if not profile["academic_structure"]:
        flags.append("no recognisable academic structure")
    if profile["pages"] < 8:
        flags.append(f"short document ({profile['pages']} pages)")
    if profile["fragmented_pages"] >= 3:
        flags.append(f"glyph-by-glyph text on {profile['fragmented_pages']} pages")
    if profile["structured_text_loss_pages"]:
        flags.append(
            f"structured extraction loses text on {profile['structured_text_loss_pages']} pages"
        )
    if profile["garbage_ratio"] > 0.002:
        flags.append(f"garbage-glyph ratio {profile['garbage_ratio']}")
    if profile["plausible_word_ratio"] < 0.8:
        flags.append(f"plausible-word ratio {profile['plausible_word_ratio']}")
    if profile["image_only_pages"]:
        flags.append(f"{profile['image_only_pages']} image-only page(s)")
    if any("premature end of data" in w for w in profile.get("mupdf_warnings", [])):
        flags.append("truncated compressed stream reported by MuPDF")
    if not profile["arxiv_stamp_found"]:
        flags.append("no arXiv stamp (non-arXiv rendering of the paper)")
    if (
        registry
        and profile["arxiv_stamp_version"]
        and registry.get("latest_version")
        and profile["arxiv_stamp_version"] < registry["latest_version"]
    ):
        flags.append(
            f"older version v{profile['arxiv_stamp_version']} "
            f"(arXiv latest v{registry['latest_version']})"
        )
    return flags


KNOWN_TEMPLATES = {
    "NeurIPS paper checklist": re.compile(
        r"do the main claims made in the abstract and introduction accurately reflect"
    ),
    "ICLR reproducibility/ethics statement": re.compile(
        r"\b(?:reproducibility|ethics) statement\b"
    ),
    "NeurIPS/ICML broader impact statement": re.compile(r"\bbroader impacts? statement\b"),
}


def boilerplate_report(texts: dict[str, str], k: int = 8, min_docs: int = 3) -> dict:
    """Share of each document's word k-grams that also occur in >= `min_docs` other documents.

    High values indicate shared template text (checklists, licence blocks, standard prompts)
    rather than duplicated papers.
    """
    grams_by_doc: dict[str, set[str]] = {}
    df: dict[str, int] = {}
    for i, t in texts.items():
        w = normalize_text(t).split()
        g = {" ".join(w[j : j + k]) for j in range(max(0, len(w) - k + 1))}
        grams_by_doc[i] = g
        for x in g:
            df[x] = df.get(x, 0) + 1
    shared = {
        i: round(sum(1 for x in g if df[x] > min_docs) / len(g), 4) if g else 0.0
        for i, g in grams_by_doc.items()
    }
    templates = {
        name: sorted(i for i, t in texts.items() if pat.search(normalize_text(t)))
        for name, pat in KNOWN_TEMPLATES.items()
    }
    return {
        "k": k,
        "min_other_docs": min_docs,
        "shared_ratio_by_doc": dict(sorted(shared.items(), key=lambda kv: -kv[1])),
        "docs_over_5pct_shared": sum(v > 0.05 for v in shared.values()),
        "known_templates": templates,
    }
