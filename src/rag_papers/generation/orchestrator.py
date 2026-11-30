"""LangGraph orchestration for Mr Proffessor's research question answering.

`ResearchAssistant.ask(question, task=..., paper_ids=..., filters=..., conversation_id=...)`:
1. validate the input (non-empty, length bound, known task and papers);
2. conversation: load the last turns; rewrite a dependent follow-up into a standalone
   question (`conversation.rewrite`); the original question is kept throughout;
3. retrieval: the task's plan (`tasks.plan`), each call through the Phase 5 pipeline
   (query processing, hybrid search, fusion, dedupe, optional rerank, context
   expansion); results merged round-robin;
4. no evidence -> an `insufficient` answer without calling the LLM;
5. context construction (`evidence.build_evidence`) within the token budget;
6. generation (`prompts` + `LLMClient`); provider failures -> status `error` with the
   evidence still returned; refusals -> status `refused`;
7. parsing and validation (`answer`, `validate`); an answer with no valid citation is
   reported as `insufficient`, never as answered;
8. persistence of the turn (when a conversation is given) and the structured response.
Logging records sizes, statuses and timings, never question, passage or answer text.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from rag_papers.generation import prompts
from rag_papers.generation.answer import parse_answer
from rag_papers.generation.conversation import ConversationStore, rewrite
from rag_papers.generation.evidence import Evidence, build_evidence
from rag_papers.generation.llm import LLMClient, LLMError, LLMResponse
from rag_papers.generation.schema import AnswerOut, EvidenceOut, PassageOut
from rag_papers.generation.tasks import TaskError, merge, plan
from rag_papers.generation.validate import validate
from rag_papers.retrieval.types import Candidate, Filters

log = logging.getLogger("rag_papers.generation")


class InputError(ValueError):
    """Invalid request (empty or too long question, unknown task, paper or conversation)."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class GenerationConfig:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_tokens: int = 4000  # answer budget (thinking included)
    context_tokens: int = 12000  # evidence budget (ARCHITECTURE §8.2)
    k: int = 12  # evidence units requested from retrieval
    history_turns: int = 6
    max_question_chars: int = 4000
    # Abstain without calling the LLM when every retrieval call is flagged insufficient
    # (Phase 5 heuristic: 0/86 in-scope dev questions flagged, 2/4 out-of-scope).
    abstain_on_weak_retrieval: bool = True


def evidence_out(e: Evidence) -> EvidenceOut:
    return EvidenceOut(
        ref_id=e.ref_id,
        source_id=e.source_id,
        arxiv_id=e.arxiv_id,
        title=e.title,
        authors=list(e.authors),
        year=e.year,
        doi=e.doi,
        version=e.version,
        section=e.section_path,
        section_type=e.section_type,
        chunk_type=e.chunk_type,
        page_start=e.page_start,
        page_end=e.page_end,
        hit_chunk_id=e.hit_chunk_id,
        chunk_ids=e.chunk_ids,
        final_rank=e.retrieval.get("final_rank"),
        passages=[PassageOut(**p.__dict__) for p in e.passages],
        missing_metadata=e.missing,
    )


class AnswerState(TypedDict, total=False):
    """Per-request state. Connections and clients stay on the assistant.

    Conversation history is persisted by ConversationStore. No graph checkpointer
    or automatic replay is configured.
    """

    question: str
    task: str
    paper_ids: tuple[str, ...]
    filters: Filters | None
    conversation_id: str | None
    asked: bool
    history: list[tuple[str, str]]
    standalone: str
    rewrite: dict
    merged: list[Candidate]
    base: dict
    generation: dict
    evidence: list[Evidence]
    evidence_out: list[EvidenceOut]
    response: LLMResponse
    out: AnswerOut
    timings: dict[str, float]
    started: float


class ResearchAssistant:
    def __init__(
        self,
        conn,
        pipeline,
        llm: LLMClient | None,
        cfg: GenerationConfig | None = None,
        store: ConversationStore | None = None,
    ):
        self.conn = conn
        self.pipeline = pipeline
        self.llm = llm
        self.cfg = cfg or GenerationConfig()
        self.store = store or ConversationStore(conn)
        self.graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AnswerState)
        for name, node in (
            ("validate_input", self._validate_input),
            ("rewrite", self._rewrite),
            ("retrieve", self._retrieve),
            ("build_evidence", self._build_evidence),
            ("generate", self._generate),
            ("validate_answer", self._validate_answer),
            ("finish", self._finish_node),
        ):
            graph.add_node(name, node)
        graph.add_edge(START, "validate_input")
        graph.add_edge("validate_input", "rewrite")
        graph.add_edge("rewrite", "retrieve")
        graph.add_conditional_edges(
            "retrieve",
            self._after_retrieval,
            {"finish": "finish", "build_evidence": "build_evidence"},
        )
        graph.add_conditional_edges(
            "build_evidence",
            self._after_evidence,
            {"finish": "finish", "generate": "generate"},
        )
        graph.add_conditional_edges(
            "generate",
            self._after_generation,
            {"finish": "finish", "validate_answer": "validate_answer"},
        )
        graph.add_edge("validate_answer", "finish")
        graph.add_edge("finish", END)
        return graph.compile(name="Mr Proffessor")

    @staticmethod
    def _after_retrieval(state: AnswerState) -> str:
        return "finish" if "out" in state else "build_evidence"

    @staticmethod
    def _after_evidence(state: AnswerState) -> str:
        return "finish" if "out" in state else "generate"

    @staticmethod
    def _after_generation(state: AnswerState) -> str:
        return "finish" if "out" in state else "validate_answer"

    @staticmethod
    def _timing(state: AnswerState, name: str, since: float) -> dict[str, float]:
        return {**state["timings"], name: round((time.perf_counter() - since) * 1000, 1)}

    # -- input -------------------------------------------------------------------------
    def _check(self, question, task, paper_ids, conversation_id) -> str:
        q = " ".join((question or "").split())
        if task not in prompts.TASKS:
            raise InputError("unknown_task", f"task must be one of {sorted(prompts.TASKS)}")
        if not q and task != "summary":
            raise InputError("empty_question", "the question is empty")
        if len(q) > self.cfg.max_question_chars:
            raise InputError(
                "question_too_long", f"the question exceeds {self.cfg.max_question_chars} chars"
            )
        if paper_ids:
            known = {
                r[0]
                for r in self.conn.execute(
                    "SELECT arxiv_id FROM documents WHERE arxiv_id = ANY(%s)", (list(paper_ids),)
                )
            }
            unknown = sorted(set(paper_ids) - known)
            if unknown:
                raise InputError("unknown_paper", f"unknown paper id(s): {unknown}")
        if conversation_id is not None and not self.store.exists(conversation_id):
            raise InputError("unknown_conversation", "conversation not found")
        return q

    # -- retrieval ---------------------------------------------------------------------
    def retrieve(self, query: str, task: str, paper_ids, filters, k):
        calls = plan(task, query, tuple(paper_ids), filters, k)
        results = []
        for call in calls:
            res = self.pipeline.search(call.query, call.filters, **call.overrides)
            results.append((call, res))
        merged = merge([r.candidates for _, r in results], k)
        return merged, results

    # -- main --------------------------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        task: str = "qa",
        paper_ids: tuple[str, ...] | list[str] = (),
        filters: Filters | None = None,
        conversation_id: str | None = None,
    ) -> AnswerOut:
        result = self.graph.invoke(
            {
                "question": question,
                "task": task,
                "paper_ids": tuple(dict.fromkeys(paper_ids)),
                "filters": filters,
                "conversation_id": conversation_id,
                "timings": {},
                "started": time.perf_counter(),
            }
        )
        return result["out"]

    def _validate_input(self, state: AnswerState) -> dict:
        q = self._check(
            state["question"], state["task"], state["paper_ids"], state["conversation_id"]
        )
        return {"question": q or "Summarise this paper.", "asked": bool(q)}

    def _rewrite(self, state: AnswerState) -> dict:
        cid = state["conversation_id"]
        history = self.store.history(cid, self.cfg.history_turns) if cid else []
        previous = self.store.last_user_question(cid) if cid else None
        standalone, rw = rewrite(state["question"], history, self.llm, previous)
        return {
            "history": history,
            "standalone": standalone,
            "rewrite": rw,
            "timings": self._timing(state, "rewrite", state["started"]),
        }

    def _retrieve(self, state: AnswerState) -> dict:
        t = time.perf_counter()
        q, task = state["question"], state["task"]
        standalone = state["standalone"]
        filters, conversation_id = state["filters"], state["conversation_id"]
        try:
            merged, results = self.retrieve(
                standalone if state["asked"] else "", task, state["paper_ids"], filters, self.cfg.k
            )
        except TaskError as e:
            raise InputError("invalid_task_arguments", str(e)) from None
        retrieval = {
            "calls": [
                {
                    "label": c.label,
                    "query": c.query,
                    "insufficient": r.insufficient,
                    "candidates": len(r.candidates),
                    "diagnostics": r.diagnostics,
                    "timings_ms": r.timings_ms,
                }
                for c, r in results
            ],
            "filters": {
                k: v
                for k, v in (filters.__dict__ if filters else {}).items()
                if v not in ((), None)
            },
            "insufficient": all(r.insufficient for _, r in results),
            "stages": {
                f"{c.label}:{name}": [
                    {"chunk_id": s.chunk_id, "score": round(s.score, 5), "rank": s.rank}
                    for s in lst[:50]
                ]
                for c, r in results
                for name, lst in r.stages.items()
            },
        }
        base = {
            "conversation_id": conversation_id,
            "question": q,
            "standalone_question": standalone,
            "task": task,
            "retrieval": retrieval,
        }
        gen = {
            "llm": getattr(self.llm, "name", None),
            "prompt_version": prompts.PROMPT_VERSION,
            "effort": self.cfg.effort,
            "rewrite": state["rewrite"],
        }
        update = {
            "merged": merged,
            "base": base,
            "generation": gen,
            "timings": self._timing(state, "retrieval", t),
        }
        if not merged:
            update["out"] = AnswerOut(
                **base,
                status="insufficient",
                answer="No passages in the corpus match this question.",
                warnings=["no_evidence_retrieved"],
                generation={**gen, "skipped": "no_evidence"},
            )
        return update

    def _build_evidence(self, state: AnswerState) -> dict:
        t = time.perf_counter()
        evidence = build_evidence(self.conn, state["merged"], self.cfg.context_tokens)
        ev_out = [evidence_out(e) for e in evidence]
        update = {
            "evidence": evidence,
            "evidence_out": ev_out,
            "timings": self._timing(state, "context", t),
        }
        if state["base"]["retrieval"]["insufficient"] and self.cfg.abstain_on_weak_retrieval:
            update["out"] = AnswerOut(
                **state["base"],
                status="insufficient",
                answer="The corpus does not appear to contain evidence for this question: the "
                "closest passages match it only weakly. They are listed for inspection.",
                evidence=ev_out,
                warnings=["weak_retrieval_abstained"],
                generation={**state["generation"], "skipped": "weak_retrieval"},
            )
        return update

    def _generate(self, state: AnswerState) -> dict:
        if self.llm is None:
            return {
                "out": AnswerOut(
                    **state["base"],
                    status="error",
                    answer="",
                    evidence=state["evidence_out"],
                    warnings=["llm_unavailable"],
                    generation={**state["generation"], "skipped": "no_llm"},
                )
            }
        t = time.perf_counter()
        note = ""
        if state["base"]["retrieval"]["insufficient"]:
            note = (
                "Note: retrieval found only weak matches for this question; check whether the "
                "passages actually address it before answering."
            )
        msgs = prompts.build_messages(
            state["question"], state["task"], state["evidence"], state["history"], note
        )
        try:
            resp = self.llm.generate(
                system=prompts.system_blocks(),
                messages=msgs,
                max_tokens=self.cfg.max_tokens,
                effort=self.cfg.effort,
            )
        except LLMError as e:
            return {
                "timings": self._timing(state, "generation", t),
                "out": AnswerOut(
                    **state["base"],
                    status="error",
                    answer="",
                    evidence=state["evidence_out"],
                    warnings=[f"llm_{e.kind}"],
                    generation={**state["generation"], "error": e.kind},
                ),
            }
        return {"response": resp, "timings": self._timing(state, "generation", t)}

    def _validate_answer(self, state: AnswerState) -> dict:
        t = time.perf_counter()
        resp, evidence = state["response"], state["evidence"]
        base, gen, ev_out = state["base"], state["generation"], state["evidence_out"]
        parsed = parse_answer(resp)
        claims, citations, summary = validate(self.conn, parsed, evidence)
        warnings: list[str] = []
        status = parsed.status
        if resp.stop_reason == "refusal":
            status = "refused"
            warnings.append("model_refused")
        elif resp.stop_reason == "max_tokens":
            warnings.append("answer_truncated")
        if status is None:
            status = "partial" if summary.citations_valid else "insufficient"
            warnings.append("missing_status_line")
        if status in ("answered", "partial") and summary.citations_valid == 0:
            status = "insufficient"
            warnings.append("no_valid_citations")
        if summary.invalid_citations:
            warnings.append(f"invalid_citations_removed:{len(summary.invalid_citations)}")
        if summary.uncited:
            warnings.append(f"uncited_claims:{summary.uncited}")
        if summary.unsupported:
            warnings.append(f"unsupported_claims:{summary.unsupported}")
        out = AnswerOut(
            **base,
            status=status,
            answer=parsed.body,
            uncertainty=parsed.uncertainty,
            claims=claims,
            citations=citations,
            evidence=ev_out,
            validation=summary,
            warnings=warnings,
            generation={
                **gen,
                "model": resp.model,
                "stop_reason": resp.stop_reason,
                "usage": resp.usage,
                "refusal": resp.refusal,
                "fallback_used": resp.fallback_used,
            },
        )
        return {"out": out, "timings": self._timing(state, "validation", t)}

    def _finish_node(self, state: AnswerState) -> dict:
        return {
            "out": self._finish(
                state["out"], dict(state["timings"]), state["started"], state["conversation_id"]
            )
        }

    def _finish(self, out: AnswerOut, timings, t0, conversation_id) -> AnswerOut:
        timings["total"] = round((time.perf_counter() - t0) * 1000, 1)
        out.timings_ms = timings
        if conversation_id:
            out.message_id = self.store.add_turn(
                conversation_id, out.question, out.standalone_question, out.task, out
            )
        log.info(
            "answer q=%s task=%s status=%s evidence=%d citations=%d timings=%s",
            hashlib.sha256(out.question.encode()).hexdigest()[:10],
            out.task,
            out.status,
            len(out.evidence),
            len(out.citations),
            timings,
        )
        return out
