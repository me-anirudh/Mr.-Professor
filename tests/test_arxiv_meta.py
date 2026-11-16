from __future__ import annotations

import io
from pathlib import Path

from rag_papers.profiling import arxiv_meta as am

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v3</id>
    <updated>2021-03-01T00:00:00Z</updated>
    <published>2021-01-02T00:00:00Z</published>
    <title>A Synthetic
      Paper Title</title>
    <summary>  An abstract
      over lines. </summary>
    <author><name>Ada Example</name></author>
    <author><name>Bob Sample</name></author>
    <arxiv:doi>10.1234/xyz</arxiv:doi>
    <arxiv:journal_ref>Proc. Synthetic Conf. 2021</arxiv:journal_ref>
    <arxiv:comment>12 pages</arxiv:comment>
    <arxiv:primary_category term="cs.LG"/>
    <category term="cs.LG"/><category term="cs.AI"/>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_bad</id>
    <title>Error</title>
  </entry>
</feed>"""


def test_parse_feed_extracts_fields_and_skips_errors() -> None:
    meta = am.parse_feed(FEED)
    assert list(meta) == ["2101.00001"]
    m = meta["2101.00001"]
    assert m["title"] == "A Synthetic Paper Title"
    assert m["authors"] == ["Ada Example", "Bob Sample"]
    assert m["abstract"] == "An abstract over lines."
    assert m["latest_version"] == 3
    assert m["primary_category"] == "cs.LG"
    assert m["categories"] == ["cs.LG", "cs.AI"]
    assert m["doi"] == "10.1234/xyz"
    assert m["journal_ref"] == "Proc. Synthetic Conf. 2021"


def test_parse_feed_rejects_entity_expansion() -> None:
    bomb = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><feed>&a;</feed>'
    try:
        am.parse_feed(bomb)
    except Exception as exc:  # defusedxml raises on DTD entities
        assert "Entities" in type(exc).__name__ or "DTD" in type(exc).__name__
    else:
        raise AssertionError("entity declaration was accepted")


def test_fetch_all_batches_caches_and_rate_limits(tmp_path: Path, monkeypatch) -> None:
    calls: list[str] = []
    sleeps: list[float] = []

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        calls.append(req.full_url)
        assert req.get_header("User-agent") == am.USER_AGENT
        return Resp(FEED)

    monkeypatch.setattr(am, "BATCH_SIZE", 2)
    ids = ["2101.00001", "2101.00002", "2101.00003"]
    out = am.fetch_all(ids, tmp_path, opener=opener, sleep=sleeps.append)
    assert len(calls) == 2 and "id_list=2101.00001%2C2101.00002" in calls[0]
    assert len(sleeps) == 1 and sleeps[0] > 0  # spaced requests
    assert "2101.00001" in out
    assert len(list(tmp_path.glob("batch_*.xml"))) == 2
    am.fetch_all(ids, tmp_path, opener=opener, sleep=sleeps.append)
    assert len(calls) == 2  # second run served entirely from cache
