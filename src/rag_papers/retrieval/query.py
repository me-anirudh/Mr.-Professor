"""Query processing: normalisation, explicit-filter parsing, intent, enhancement.

Deterministic rules only (no LLM in Phase 5):
- explicit filters written in the question are parsed: arXiv IDs, years ("in 2024",
  "since 2023", "before 2025", "between 2023 and 2025") and authors ("by Christiano",
  "Hubinger et al."). An author or ID is applied only if it matches at least one paper in
  the corpus, so a misparsed name never empties the result set; every parse is recorded in
  `Query.notes`. Filters passed by the caller always win over parsed ones.
- intent classification (method, results, limitation, comparison, list, definition,
  author, paper_lookup, general) is reported for downstream use and drives decomposition.
- optional enhancement, evaluated in docs/experiments/RETRIEVAL_EVALUATION.md:
  acronym expansion (corpus-mined "long form (ACR)" definitions appended to the keyword
  query) and comparison decomposition ("A vs B" -> sub-queries for A and for B, each
  retrieved and fused, so both sides are represented).
The original question is always kept (`Query.text`); parsed filter phrases are removed
only from the search text.
"""

from __future__ import annotations

import re
from dataclasses import replace

from rag_papers.retrieval.types import Filters, Query

ARXIV_ID = re.compile(r"\b(?:arxiv:?\s*)?(\d{4}\.\d{4,5})(?:v\d+)?\b", re.I)
YEAR_RANGE = re.compile(r"\bbetween\s+((?:19|20)\d\d)\s+and\s+((?:19|20)\d\d)\b", re.I)
YEAR_FROM = re.compile(r"\b(?:since|after|from)\s+((?:19|20)\d\d)\b", re.I)
YEAR_TO = re.compile(r"\bbefore\s+((?:19|20)\d\d)\b", re.I)
YEAR_IN = re.compile(r"\b(?:in|during|published in|from the year)\s+((?:19|20)\d\d)\b", re.I)
NAME = r"([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){0,2})"
AUTHOR_BY = re.compile(
    r"\b(?:papers?|work|research|studies|articles?)?\s*(?:written\s+|authored\s+|co-authored\s+)?"
    r"by\s+" + NAME
)
AUTHOR_ETAL = re.compile(NAME + r"\s+et\s+al\.?")
COMPARE = [
    re.compile(
        r"^\s*compare\s+(?P<a>.+?)\s+(?:and|with|to|versus|vs\.?)\s+(?P<b>.+?)"
        r"(?P<tail>\s+(?:in terms of|on|for|regarding)\s+.+)?\s*\??$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:what (?:is|are) the )?differences? between\s+(?P<a>.+?)\s+and\s+"
        r"(?P<b>.+?)(?P<tail>\s+(?:in terms of|on|for|regarding)\s+.+)?\s*\??$",
        re.I,
    ),
    re.compile(
        r"^\s*(?P<a>[^?]+?)\s+(?:vs\.?|versus)\s+(?P<b>[^?]+?)"
        r"(?P<tail>\s+(?:in terms of|on|for|regarding)\s+.+)?\s*\??$",
        re.I,
    ),
]
INTENTS = [
    ("comparison", re.compile(r"\b(compare|comparison|versus|vs\.?|differences? between)\b", re.I)),
    (
        "limitation",
        re.compile(r"\b(limitations?|weakness(es)?|shortcomings?|drawbacks?|fail(s|ure)?)\b", re.I),
    ),
    (
        "results",
        re.compile(
            r"\b(results?|performance|accuracy|success rate|benchmark(ed)? (score|results)"
            r"|how well|outperform)",
            re.I,
        ),
    ),
    (
        "list",
        re.compile(
            r"\b(which|what) (papers|studies|works|methods|benchmarks)\b"
            r"|\bpapers (that|which|on|about)\b|\bstudies (that|using)\b",
            re.I,
        ),
    ),
    (
        "method",
        re.compile(
            r"\b(how (does|do|is|are|can)|method(ology)?|approach|algorithm|procedure|explain)\b",
            re.I,
        ),
    ),
    ("definition", re.compile(r"^\s*(what is|what are|define|definition of)\b", re.I)),
]
STOP_NAMES = {"The", "This", "These", "That", "A", "An", "In", "On", "Large", "Language"}


def classify_intent(text: str) -> str:
    for name, pat in INTENTS:
        if pat.search(text):
            return name
    return "general"


def decompose(text: str) -> tuple[str, ...]:
    for pat in COMPARE:
        m = pat.match(text)
        if m:
            tail = (m.group("tail") or "").strip()
            a, b = m.group("a").strip(" ,"), m.group("b").strip(" ,")
            if a and b and a.lower() != b.lower():
                return tuple(f"{x} {tail}".strip() for x in (a, b))
    return ()


def expand_acronyms(text: str, acronyms: dict[str, str]) -> tuple[str, list[str]]:
    added = []
    for tok in re.findall(r"\b[A-Z][A-Za-z0-9]{1,9}\b", text):
        base = tok[:-1] if tok.endswith("s") and tok[:-1] in acronyms else tok
        form = acronyms.get(base)
        if form and form not in text.lower() and form not in added:
            added.append(form)
    return (f"{text} {' '.join(added)}" if added else text), added


class QueryProcessor:
    def __init__(
        self,
        conn,
        acronyms: dict[str, str] | None = None,
        expand: bool = False,
        decompose_comparisons: bool = False,
    ):
        self.conn = conn
        self.acronyms = acronyms or {}
        self.expand = expand
        self.decompose = decompose_comparisons

    def _papers_with_author(self, name: str) -> int:
        from rag_papers.retrieval.filters import like

        return self.conn.execute(
            "SELECT count(*) FROM document_metadata_resolved m WHERE m.field = 'authors'"
            " AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(m.value) a WHERE a ILIKE %s)",
            (like(name),),
        ).fetchone()[0]

    def _known_ids(self, ids: list[str]) -> list[str]:
        rows = self.conn.execute(
            "SELECT arxiv_id FROM document_files WHERE is_active AND arxiv_id = ANY(%s)", (ids,)
        ).fetchall()
        return sorted(r[0] for r in rows)

    def process(self, text: str, filters: Filters | None = None) -> Query:
        original = " ".join(text.split())
        flt = filters or Filters()
        notes: list[str] = []
        search = original
        # arXiv IDs
        ids = [m.group(1) for m in ARXIV_ID.finditer(original)]
        if ids and not flt.arxiv_ids:
            known = self._known_ids(ids)
            if known:
                flt = replace(flt, arxiv_ids=tuple(known))
                search = ARXIV_ID.sub(" ", search)
                notes.append(f"parsed arXiv id filter {known}")
            else:
                notes.append(f"arXiv id(s) {ids} not in the corpus; not applied")
        # years
        if flt.year_from is None and flt.year_to is None:
            if m := YEAR_RANGE.search(search):
                flt = replace(flt, year_from=int(m.group(1)), year_to=int(m.group(2)))
            elif m := YEAR_FROM.search(search):
                flt = replace(flt, year_from=int(m.group(1)))
            elif m := YEAR_TO.search(search):
                flt = replace(flt, year_to=int(m.group(1)) - 1)
            elif m := YEAR_IN.search(search):
                flt = replace(flt, year_from=int(m.group(1)), year_to=int(m.group(1)))
            if m:
                search = search.replace(m.group(0), " ")
                notes.append(f"parsed year filter {flt.year_from}..{flt.year_to}")
        # authors
        if not flt.authors:
            for pat in (AUTHOR_ETAL, AUTHOR_BY):
                m = pat.search(search)
                if not m:
                    continue
                name = m.group(1).strip()
                surname = name.split()[-1]
                if surname in STOP_NAMES:
                    continue
                if self._papers_with_author(surname):
                    flt = replace(flt, authors=(surname,))
                    search = search.replace(m.group(0), " ")
                    notes.append(f"parsed author filter '{surname}'")
                else:
                    notes.append(f"'{name}' matches no author in the corpus; not applied")
                break
        search = " ".join(search.split()) or original
        intent = classify_intent(original)
        if flt.authors and intent == "general":
            intent = "author"
        if flt.arxiv_ids and intent == "general":
            intent = "paper_lookup"
        q = Query(text=original, filters=flt, intent=intent, notes=notes)
        q.rewritten = search if search != original else None
        if self.expand and self.acronyms:
            lexical, added = expand_acronyms(search, self.acronyms)
            if added:
                q.lexical_text = lexical
                notes.append(f"acronym expansion for keyword search: {added}")
        if self.decompose and intent == "comparison":
            subs = decompose(search)
            if subs:
                q.sub_queries = subs
                notes.append(f"decomposed into {list(subs)}")
        return q
