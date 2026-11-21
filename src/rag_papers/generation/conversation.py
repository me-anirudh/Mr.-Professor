"""Conversations (ARCHITECTURE §11).

State lives in `conversations` / `messages` / `answer_citations` / `retrieval_traces`,
apart from the corpus tables. Per turn:
- a question that does not depend on earlier turns is used as is, so unrelated history
  cannot contaminate retrieval;
- a dependent follow-up (pronouns or references such as "it", "that paper", "the second
  method", or a very short question) is rewritten into a standalone question by the LLM
  from the last turns. The rewrite is validated (one line, bounded length, not an
  answer); if it fails or no LLM is available, the previous user question is prepended
  instead (`heuristic`), so retrieval still has the referent;
- retrieval uses only the standalone question; generation also receives the last
  `history_turns` turns as plain text (questions and answers without citations).
"""

from __future__ import annotations

import json
import re
import uuid

from rag_papers.generation.llm import LLMClient, LLMError
from rag_papers.generation.prompts import REWRITE_SYSTEM

DEPENDENT = re.compile(
    r"\b(it|its|they|them|their|theirs|this|that|these|those|he|she|his|her|"
    r"the (paper|papers|method|methods|approach|model|models|authors?|study|work|"
    r"results?|first|second|third|former|latter|same|above|previous|last one)|"
    r"(first|second|third) one|both|either|neither)\b",
    re.I,
)
FOLLOW_START = re.compile(r"^\s*(and|also|what about|how about|why|so|then)\b", re.I)


def is_dependent(question: str) -> bool:
    return bool(
        DEPENDENT.search(question) or FOLLOW_START.match(question) or len(question.split()) < 4
    )


class ConversationStore:
    def __init__(self, conn):
        self.conn = conn

    def create(self, title: str | None = None) -> str:
        cid = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO conversations (id, title) VALUES (%s, %s)", (cid, (title or "")[:200])
        )
        return cid

    def exists(self, cid: str) -> bool:
        try:
            uuid.UUID(cid)
        except (ValueError, TypeError):
            return False
        return (
            self.conn.execute("SELECT 1 FROM conversations WHERE id = %s", (cid,)).fetchone()
            is not None
        )

    def history(self, cid: str, turns: int) -> list[tuple[str, str]]:
        """Last `turns` question/answer pairs, oldest first, as plain text."""
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id = %s"
            " ORDER BY id DESC LIMIT %s",
            (cid, 2 * turns),
        ).fetchall()
        return [(r, c) for r, c in reversed(rows)]

    def last_user_question(self, cid: str) -> str | None:
        row = self.conn.execute(
            "SELECT coalesce(standalone_question, content) FROM messages"
            " WHERE conversation_id = %s AND role = 'user' ORDER BY id DESC LIMIT 1",
            (cid,),
        ).fetchone()
        return row[0] if row else None

    def add_turn(self, cid: str, question: str, standalone: str, task: str, answer) -> int:
        """Store the user turn and the assistant answer (AnswerOut); returns the answer id."""
        with self.conn.transaction():
            self.conn.execute(
                "INSERT INTO messages (conversation_id, role, content, task, standalone_question)"
                " VALUES (%s, 'user', %s, %s, %s)",
                (cid, question, task, standalone),
            )
            mid = self.conn.execute(
                "INSERT INTO messages (conversation_id, role, content, model, usage, task,"
                " status, answer) VALUES (%s, 'assistant', %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    cid,
                    answer.answer or f"[{answer.status}]",
                    answer.generation.get("model"),
                    json.dumps(answer.generation.get("usage") or {}),
                    task,
                    answer.status,
                    answer.model_dump_json(),
                ),
            ).fetchone()[0]
            self._citations(mid, answer)
            self.conn.execute(
                "INSERT INTO retrieval_traces (message_id, query, filters, stages, latency_ms)"
                " VALUES (%s, %s, %s, %s, %s)",
                (
                    mid,
                    standalone,
                    json.dumps(answer.retrieval.get("filters") or {}),
                    json.dumps(answer.retrieval.get("stages") or {}),
                    json.dumps(answer.timings_ms),
                ),
            )
        return mid

    def _citations(self, mid: int, answer) -> None:
        n = 0
        for c in answer.citations:
            n += 1
            self.conn.execute(
                "INSERT INTO answer_citations (message_id, chunk_id, ordinal, cited_text,"
                " verified, verification, source_id) VALUES (%s, %s, %s, %s, true, %s, %s)",
                (
                    mid,
                    c.chunk_ids[0],
                    n,
                    c.cited_text,
                    json.dumps(
                        {
                            "citation_id": c.citation_id,
                            "pages": [c.page_start, c.page_end],
                            "page_precision": c.page_precision,
                            "chunk_ids": c.chunk_ids,
                        }
                    ),
                    c.source_id,
                ),
            )
        for inv in answer.validation.invalid_citations if answer.validation else []:
            n += 1
            self.conn.execute(
                "INSERT INTO answer_citations (message_id, chunk_id, ordinal, cited_text,"
                " verified, verification) VALUES (%s, NULL, %s, %s, false, %s)",
                (mid, n, inv.cited_text or "", json.dumps(inv.model_dump())),
            )

    def get(self, cid: str) -> dict | None:
        row = self.conn.execute(
            "SELECT id::text, title, created_at FROM conversations WHERE id = %s", (cid,)
        ).fetchone()
        if row is None:
            return None
        msgs = [
            {
                "id": m[0],
                "role": m[1],
                "content": m[2],
                "task": m[3],
                "standalone_question": m[4],
                "status": m[5],
                "answer": m[6],
                "created_at": m[7].isoformat(),
            }
            for m in self.conn.execute(
                "SELECT id, role, content, task, standalone_question, status, answer, created_at"
                " FROM messages WHERE conversation_id = %s ORDER BY id",
                (cid,),
            )
        ]
        return {
            "id": row[0],
            "title": row[1],
            "created_at": row[2].isoformat(),
            "messages": msgs,
        }


def rewrite(
    question: str, history: list[tuple[str, str]], llm: LLMClient | None, previous: str | None
) -> tuple[str, dict]:
    """Standalone question for retrieval, plus how it was obtained."""
    if not history or not is_dependent(question):
        return question, {"method": "none"}
    if llm is not None:
        transcript = "\n".join(
            f"{'User' if r == 'user' else 'Assistant'}: {t[:600]}" for r, t in history[-6:]
        )
        try:
            resp = llm.generate(
                system=[{"type": "text", "text": REWRITE_SYSTEM}],
                messages=[
                    {
                        "role": "user",
                        "content": f"Conversation:\n{transcript}\n\nFollow-up question:\n"
                        f"{question}",
                    }
                ],
                max_tokens=300,
                effort="low",
            )
            out = " ".join(resp.text.split())
            if (
                out
                and "\n" not in resp.text.strip()
                and len(out) <= 3 * len(question) + 300
                and not out.lower().startswith("status:")
            ):
                return out, {"method": "llm", "model": resp.model}
            reason = "invalid_rewrite"
        except LLMError as e:
            reason = f"llm_{e.kind}"
    else:
        reason = "no_llm"
    if previous:
        return f"{previous} {question}", {"method": "heuristic", "reason": reason}
    return question, {"method": "none", "reason": reason}
