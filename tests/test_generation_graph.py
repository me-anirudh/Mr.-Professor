"""Exercise the real LangGraph without a database server or model downloads."""

from types import SimpleNamespace

import pytest

from rag_papers.generation import orchestrator
from rag_papers.generation.evidence import Evidence, Passage
from rag_papers.generation.llm import LLMError, LLMResponse, RawCitation, TextSegment
from rag_papers.generation.orchestrator import GenerationConfig, InputError, ResearchAssistant

TEXT = "Preference optimization trains a policy using preference pairs."


class MemoryStore:
    def __init__(self):
        self.turns = []

    def exists(self, cid):
        return cid == "conversation"

    def history(self, cid, limit):
        return [("user", "What is preference optimization?"), ("assistant", TEXT)]

    def last_user_question(self, cid):
        return "What is preference optimization?"

    def add_turn(self, *args):
        self.turns.append(args)
        return len(self.turns)


class Connection:
    def execute(self, sql, params):
        if "SELECT arxiv_id FROM documents" in sql:
            return [("2401.00001",)]
        # The actual citation validator checks chunk membership and page provenance.
        assert "FROM chunks c JOIN document_files" in sql
        return [(1, "2401.00001", 1, 1, 2, True)]


class Pipeline:
    def __init__(self):
        self.calls = []
        self.empty = False
        self.weak = False

    def search(self, query, filters, **overrides):
        self.calls.append((query, filters, overrides))
        candidate = SimpleNamespace(chunk_id=1, final_rank=1)
        return SimpleNamespace(
            candidates=[] if self.empty else [candidate],
            insufficient=self.weak or self.empty,
            diagnostics={},
            timings_ms={},
            stages={},
        )


class Model:
    name = "scripted"

    def __init__(self):
        self.calls = []
        self.error = None
        self.stop = "end_turn"
        self.cite = True

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        if kwargs["max_tokens"] == 300:
            return LLMResponse(
                [TextSegment("What are the limitations of preference optimization?")],
                "end_turn",
                "test-model",
            )
        cits = [RawCitation("search_result_location", TEXT, 0, 0, 1, None, None)]
        return LLMResponse(
            [TextSegment("Status: answered\n"), TextSegment(TEXT, cits if self.cite else [])],
            self.stop,
            "test-model",
        )


@pytest.fixture()
def assistant(monkeypatch):
    evidence = Evidence(
        ref_id="E1",
        source_id="arxiv:2401.00001v1#chunk=1",
        arxiv_id="2401.00001",
        file_sha256="sha",
        version=1,
        title="Test paper",
        authors=("A. Author",),
        year=2024,
        doi=None,
        section_path="Method",
        section_type="body",
        chunk_type="child",
        hit_chunk_id=1,
        chunk_ids=[1],
        passages=[Passage(TEXT, 1, 1, 1, "block")],
        tokens=20,
        retrieval={"final_rank": 1},
    )
    monkeypatch.setattr(orchestrator, "build_evidence", lambda *_: [evidence])
    return ResearchAssistant(Connection(), Pipeline(), Model(), store=MemoryStore())


def test_graph_validates_citations_and_persists_once_per_invocation(assistant):
    a = assistant
    for expected_id in (1, 2):
        out = a.ask(
            "How does preference optimization train a policy?", conversation_id="conversation"
        )
        assert out.status == "answered" and out.validation.grounded
        assert out.citations[0].chunk_ids == [1]
        assert out.message_id == expected_id and len(a.store.turns) == expected_id
        assert {"rewrite", "retrieval", "context", "generation", "validation", "total"} <= (
            out.timings_ms.keys()
        )


def test_graph_no_evidence_exit_does_not_leak_state_to_next_request(assistant):
    a = assistant
    a.pipeline.empty = True
    out = a.ask("How does preference optimization work?", conversation_id="conversation")
    assert out.status == "insufficient" and out.warnings == ["no_evidence_retrieved"]
    assert not a.llm.calls and not out.evidence and len(a.store.turns) == 1
    a.pipeline.empty = False
    out = a.ask("How does preference optimization work?")
    assert out.status == "answered" and len(a.llm.calls) == 1
    assert out.message_id is None and len(a.store.turns) == 1


def test_graph_weak_evidence_exit_and_override(assistant):
    a = assistant
    a.pipeline.weak = True
    out = a.ask("How does preference optimization work?", conversation_id="conversation")
    assert out.warnings == ["weak_retrieval_abstained"] and out.evidence
    assert not a.llm.calls and len(a.store.turns) == 1
    a.cfg = GenerationConfig(abstain_on_weak_retrieval=False)
    out = a.ask("How does preference optimization work?")
    assert out.status == "answered"
    assert "weak matches" in str(a.llm.calls[0]["messages"])


@pytest.mark.parametrize(
    "mode,warning",
    [
        ("missing", "llm_unavailable"),
        ("timeout", "llm_timeout"),
    ],
)
def test_graph_generation_failure_preserves_evidence_and_finishes(assistant, mode, warning):
    if mode == "missing":
        assistant.llm = None
    else:
        assistant.llm.error = LLMError("timeout")
    out = assistant.ask("How does preference optimization work?", conversation_id="conversation")
    assert out.status == "error" and out.warnings == [warning] and out.evidence
    assert out.validation is None and len(assistant.store.turns) == 1


@pytest.mark.parametrize(
    "stop,cite,status,warning",
    [
        ("refusal", True, "refused", "model_refused"),
        ("end_turn", False, "insufficient", "no_valid_citations"),
        ("max_tokens", True, "answered", "answer_truncated"),
    ],
)
def test_graph_response_guards(assistant, stop, cite, status, warning):
    assistant.llm.stop, assistant.llm.cite = stop, cite
    out = assistant.ask("How does preference optimization work?")
    assert out.status == status and warning in out.warnings


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"question": " "}, "empty_question"),
        ({"question": "q", "task": "unknown"}, "unknown_task"),
        ({"question": "q", "task": "summary"}, "invalid_task_arguments"),
        ({"question": "q", "conversation_id": "unknown"}, "unknown_conversation"),
    ],
)
def test_graph_invalid_input_does_not_generate_or_persist(assistant, kwargs, code):
    with pytest.raises(InputError) as exc:
        assistant.ask(**kwargs)
    assert exc.value.code == code
    assert not assistant.llm.calls and not assistant.store.turns


def test_graph_summary_without_question_uses_aspect_queries(assistant):
    out = assistant.ask("", task="summary", paper_ids=["2401.00001", "2401.00001"])
    assert out.question == "Summarise this paper."
    assert "question" not in [c["label"] for c in out.retrieval["calls"]]
    assert out.status == "answered"


@pytest.mark.parametrize("use_llm", [False, True])
def test_graph_follow_up_rewrite_reaches_search_and_original_reaches_generation(assistant, use_llm):
    if not use_llm:
        assistant.llm = None
    out = assistant.ask("What are its limitations?", conversation_id="conversation")
    assert assistant.pipeline.calls[0][0] == out.standalone_question
    assert out.question == "What are its limitations?"
    if use_llm:
        assert out.generation["rewrite"]["method"] == "llm"
        assert out.standalone_question == "What are the limitations of preference optimization?"
        messages = assistant.llm.calls[-1]["messages"]
        assert messages[-1]["content"][-1]["text"].endswith(
            "<question>\nWhat are its limitations?\n</question>"
        )
        assert out.status == "answered"
    else:
        assert out.generation["rewrite"]["method"] == "heuristic"
        assert out.standalone_question.startswith("What is preference optimization?")


def test_api_exposes_project_name(assistant):
    import threading

    from fastapi.testclient import TestClient

    from rag_papers.api.app import Services, create_app

    svc = Services(assistant.conn, assistant.pipeline, assistant, threading.Lock(), "scripted")
    with TestClient(create_app(svc)) as client:
        assert client.get("/openapi.json").json()["info"]["title"] == "Mr Proffessor API"
        response = client.post("/api/v1/ask", json={"question": "How do preferences work?"})
        assert response.status_code == 200 and response.json()["status"] == "answered"
