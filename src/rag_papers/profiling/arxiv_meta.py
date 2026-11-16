"""arXiv registry metadata for the corpus (authoritative external source for arXiv IDs).

Only public arXiv identifiers are sent. Requests are batched, spaced >= 3 s apart as the
arXiv API terms ask, and every raw Atom response is cached so later runs are offline and
reproducible. Responses are untrusted XML and are parsed with `defusedxml`.
"""

from __future__ import annotations

import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

import certifi
from defusedxml import ElementTree as SafeET

API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "rag-papers-dataset-profiler/0.1 (research corpus profiling)"
BATCH_SIZE = 50
MIN_INTERVAL_S = 3.1
NS = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
}
_ID_FROM_URL = re.compile(r"arxiv\.org/abs/(?P<id>\d{4}\.\d{4,5})(?:v(?P<v>\d+))?")


def _clean(text: str | None) -> str | None:
    return re.sub(r"\s+", " ", text).strip() if text else None


def parse_feed(xml_bytes: bytes) -> dict[str, dict]:
    """Parse an arXiv Atom feed into {arxiv_id: metadata}. Error entries are skipped."""
    root = SafeET.fromstring(xml_bytes)
    out: dict[str, dict] = {}
    for entry in root.findall("a:entry", NS):
        id_url = entry.findtext("a:id", default="", namespaces=NS)
        m = _ID_FROM_URL.search(id_url)
        title = _clean(entry.findtext("a:title", namespaces=NS))
        if not m or title == "Error":
            continue
        doi = entry.findtext("arxiv:doi", namespaces=NS)
        primary = entry.find("arxiv:primary_category", NS)
        out[m.group("id")] = {
            "arxiv_id": m.group("id"),
            "latest_version": int(m.group("v")) if m.group("v") else None,
            "title": title,
            "authors": [
                _clean(a.findtext("a:name", namespaces=NS)) for a in entry.findall("a:author", NS)
            ],
            "abstract": _clean(entry.findtext("a:summary", namespaces=NS)),
            "published": entry.findtext("a:published", namespaces=NS),
            "updated": entry.findtext("a:updated", namespaces=NS),
            "primary_category": primary.get("term") if primary is not None else None,
            "categories": [c.get("term") for c in entry.findall("a:category", NS)],
            "doi": _clean(doi),
            "journal_ref": _clean(entry.findtext("arxiv:journal_ref", namespaces=NS)),
            "comment": _clean(entry.findtext("arxiv:comment", namespaces=NS)),
        }
    return out


def _verified_urlopen(req: urllib.request.Request, timeout: float):
    """urlopen with certificate verification against the certifi CA bundle.

    The python.org Windows build does not use the OS certificate store, so the default
    context fails verification; certifi supplies Mozilla's CA bundle. Verification is
    never disabled.
    """
    ctx = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(req, timeout=timeout, context=ctx)  # noqa: S310


def fetch_batch(ids: list[str], cache_file: Path, opener=_verified_urlopen) -> bytes:
    """Return the raw feed for `ids`, from cache if present, else from the API."""
    if cache_file.is_file():
        return cache_file.read_bytes()
    query = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})
    url = f"{API_URL}?{query}"  # fixed https endpoint; only the query string varies
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with opener(req, timeout=60) as resp:
        data = resp.read()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(data)
    return data


def fetch_all(
    ids: list[str], cache_dir: Path, opener=_verified_urlopen, sleep=time.sleep
) -> dict[str, dict]:
    ids = sorted(set(ids))
    result: dict[str, dict] = {}
    last_network = 0.0
    for start in range(0, len(ids), BATCH_SIZE):
        batch = ids[start : start + BATCH_SIZE]
        cache = cache_dir / f"batch_{start // BATCH_SIZE:03d}_{batch[0]}_{batch[-1]}.xml"
        if not cache.is_file():
            wait = MIN_INTERVAL_S - (time.monotonic() - last_network)
            if last_network and wait > 0:
                sleep(wait)
            last_network = time.monotonic()
        result.update(parse_feed(fetch_batch(batch, cache, opener)))
    return result
