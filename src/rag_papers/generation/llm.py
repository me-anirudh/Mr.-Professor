"""LLM clients.

`LLMClient.generate(system, messages, max_tokens, effort)` returns an `LLMResponse`: the
answer as text segments, each with the native citations Claude attached to it, plus the
stop reason, model and token usage. Provider errors become `LLMError(kind)`, so the
orchestrator never sees provider exceptions.

- `AnthropicLLM`: Claude through the official SDK (ARCHITECTURE §5.8). It uses
  `messages.stream(...).get_final_message()` (streaming protects long requests from
  timeouts) and `output_config.effort`. It omits `thinking` (Claude Opus 5.5 always uses
  adaptive thinking) and sampling parameters (rejected by the current API version).
  Server-side refusal fallbacks (`fallbacks="default"`, beta
  `server-side-fallback-2026-07-01`) are on by default. Credentials are resolved by the SDK
  from the environment (`ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN` or an `ant` profile);
  a key in `.env` is passed through without being stored in any settings object.
- `ExtractiveLLM`: an offline, deterministic stand-in with no model. It cites the passages
  that share the most words with the question and returns their text verbatim. It
  exercises the full pipeline (prompt -> citations -> validation -> API) without
  credentials. It is not a quality baseline, and its outputs are labelled with its name.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class RawCitation:
    type: str
    cited_text: str
    search_result_index: int = -1
    start_block_index: int = -1
    end_block_index: int = -1
    source: str | None = None
    title: str | None = None


@dataclass
class TextSegment:
    text: str
    citations: list[RawCitation] = field(default_factory=list)


@dataclass
class LLMResponse:
    segments: list[TextSegment]
    stop_reason: str | None
    model: str
    usage: dict = field(default_factory=dict)
    refusal: dict | None = None
    fallback_used: bool = False

    @property
    def text(self) -> str:
        return "".join(s.text for s in self.segments)


class LLMError(Exception):
    """kind: unavailable | auth | timeout | connection | rate_limit | overloaded |
    bad_request | server | unknown."""

    def __init__(self, kind: str, message: str = ""):
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind


class LLMClient(Protocol):
    name: str

    def generate(
        self, *, system: list[dict], messages: list[dict], max_tokens: int, effort: str
    ) -> LLMResponse: ...


def _dotenv_key(repo_root) -> str | None:
    from dotenv import dotenv_values

    env = repo_root / ".env"
    if not env.is_file():
        return None
    v = (dotenv_values(env).get("ANTHROPIC_API_KEY") or "").strip()
    return v or None


class AnthropicLLM:
    def __init__(
        self,
        model: str,
        *,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        fallbacks: bool = True,
        repo_root=None,
        client=None,
    ):
        self.model = model
        self.name = f"anthropic:{model}"
        self.fallbacks = fallbacks
        if client is None:
            import anthropic

            kwargs: dict = {"timeout": timeout_s, "max_retries": max_retries}
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                key = _dotenv_key(repo_root) if repo_root is not None else None
                if key:
                    kwargs["api_key"] = key
            client = anthropic.Anthropic(**kwargs)
        self.client = client

    def available(self) -> bool:
        """True when the SDK resolved some credential (key, token or profile)."""
        c = self.client
        return any(getattr(c, a, None) for a in ("api_key", "auth_token", "credentials"))

    def generate(
        self, *, system: list[dict], messages: list[dict], max_tokens: int, effort: str
    ) -> LLMResponse:

        if not self.available():
            raise LLMError("unavailable", "no Anthropic credentials configured")
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": effort},
        }
        try:
            return self._call(kwargs, self.fallbacks)
        except LLMError as e:
            if not (self.fallbacks and e.kind == "bad_request"):
                raise
            # the fallback parameter may not be accepted for this model/account: retry once
            # without it and stop sending it (recorded on the response)
            self.fallbacks = False
            resp = self._call(kwargs, False)
            resp.usage["fallbacks_disabled_after"] = str(e)[:200]
            return resp

    def _call(self, kwargs: dict, fallbacks: bool) -> LLMResponse:
        import anthropic

        try:
            if fallbacks:
                with self.client.beta.messages.stream(
                    betas=[FALLBACK_BETA], fallbacks="default", **kwargs
                ) as stream:
                    msg = stream.get_final_message()
            else:
                with self.client.messages.stream(**kwargs) as stream:
                    msg = stream.get_final_message()
        except anthropic.APITimeoutError as e:
            raise LLMError("timeout", type(e).__name__) from None
        except anthropic.APIConnectionError as e:
            raise LLMError("connection", type(e).__name__) from None
        except anthropic.AuthenticationError as e:
            raise LLMError("auth", type(e).__name__) from None
        except anthropic.PermissionDeniedError as e:
            raise LLMError("auth", type(e).__name__) from None
        except anthropic.RateLimitError as e:
            raise LLMError("rate_limit", type(e).__name__) from None
        except anthropic.BadRequestError as e:
            raise LLMError("bad_request", _safe_message(e)) from None
        except anthropic.APIStatusError as e:
            kind = "overloaded" if getattr(e, "status_code", 0) == 529 else "server"
            raise LLMError(kind, f"HTTP {getattr(e, 'status_code', '?')}") from None
        except TypeError as e:  # raised by the SDK before sending when no auth resolves
            raise LLMError("unavailable", str(e)[:120]) from None
        return convert_message(msg)


def _safe_message(e) -> str:
    """Provider error text without echoing request content."""
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error") or {}
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
    return type(e).__name__


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def convert_message(msg) -> LLMResponse:
    """SDK message (or a dict of the same shape) -> LLMResponse. Non-text blocks
    (thinking, fallback markers) are skipped; unknown citation types are kept with
    invalid indices so validation rejects them."""
    segments: list[TextSegment] = []
    fallback = False
    for block in _get(msg, "content", []) or []:
        btype = _get(block, "type")
        if btype == "fallback":
            fallback = True
        if btype != "text":
            continue
        cits = []
        for c in _get(block, "citations", None) or []:
            ctype = _get(c, "type", "unknown")
            if ctype == "search_result_location":
                cits.append(
                    RawCitation(
                        type=ctype,
                        cited_text=_get(c, "cited_text", "") or "",
                        search_result_index=int(_get(c, "search_result_index", -1)),
                        start_block_index=int(_get(c, "start_block_index", -1)),
                        end_block_index=int(_get(c, "end_block_index", -1)),
                        source=_get(c, "source"),
                        title=_get(c, "title"),
                    )
                )
            else:
                cits.append(
                    RawCitation(type=str(ctype), cited_text=_get(c, "cited_text", "") or "")
                )
        segments.append(TextSegment(_get(block, "text", "") or "", cits))
    usage = _get(msg, "usage")
    if usage is not None and not isinstance(usage, dict):
        usage = {
            k: getattr(usage, k)
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
            if getattr(usage, k, None) is not None
        }
    iterations = _get(usage, "iterations") if isinstance(usage, dict) else None
    if iterations:
        fallback = fallback or any(_get(i, "type") == "fallback_message" for i in iterations)
    stop = _get(msg, "stop_reason")
    details = _get(msg, "stop_details")
    refusal = None
    if stop == "refusal":
        refusal = (
            details
            if isinstance(details, dict)
            else ({"category": _get(details, "category")} if details is not None else {})
        )
    return LLMResponse(
        segments=segments,
        stop_reason=stop,
        model=_get(msg, "model", "") or "",
        usage=usage or {},
        refusal=refusal,
        fallback_used=fallback,
    )


# -- offline stand-in --------------------------------------------------------------------
_WORD = re.compile(r"[a-z0-9][a-z0-9\-]+")
_STOP = frozenset(
    "the a an of and or to in on for with by from is are was were be what which how does "
    "do did this that these those it its as at about into than then their there they we "
    "paper papers study studies summarise summarize summary".split()
)


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


class ExtractiveLLM:
    """Deterministic, model-free stand-in: cites the best-overlapping passages verbatim."""

    name = "extractive-offline"

    def __init__(self, max_citations: int = 3, min_overlap: int = 2):
        self.max_citations = max_citations
        self.min_overlap = min_overlap
        self.calls: list[dict] = []

    def generate(
        self, *, system: list[dict], messages: list[dict], max_tokens: int, effort: str
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": messages})
        content = messages[-1]["content"]
        if isinstance(content, str):  # a rewrite request: this stand-in cannot rewrite
            raise LLMError("unavailable", "the extractive stand-in does not rewrite questions")
        results = [b for b in content if b.get("type") == "search_result"]
        question = (
            next((b["text"] for b in content if b.get("type") == "text"), "")
            .split("<question>")[-1]
            .split("</question>")[0]
        )
        q = _terms(question)
        scored = []
        for ri, r in enumerate(results):
            for bi, blk in enumerate(r["content"]):
                ov = len(q & _terms(blk["text"]))
                if ov >= self.min_overlap:
                    scored.append((-ov, ri, bi, blk["text"], r))
        if not q:  # no content terms (e.g. "Summarise this paper."): lead passages
            scored = [(0, ri, 0, r["content"][0]["text"], r) for ri, r in enumerate(results)]
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        picked = scored[: self.max_citations]
        if not picked:
            return LLMResponse(
                [
                    TextSegment(
                        "Status: insufficient\nThe supplied passages do not address the question."
                    )
                ],
                "end_turn",
                self.name,
            )
        segs = [TextSegment("Status: answered\n")]
        for _, ri, bi, text, r in picked:
            title = r["title"].split("] ", 1)[-1].split(" | ")[0]
            segs.append(TextSegment(f"According to {title}: "))
            segs.append(
                TextSegment(
                    text,
                    [
                        RawCitation(
                            "search_result_location", text, ri, bi, bi + 1, r["source"], r["title"]
                        )
                    ],
                )
            )
            segs.append(TextSegment("\n\n"))
        segs.append(TextSegment("Uncertainty: extractive offline stand-in; no synthesis."))
        return LLMResponse(segs, "end_turn", self.name)
