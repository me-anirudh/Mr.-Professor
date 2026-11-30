"""Phase 6: grounded answer generation with verifiable citations.

Modules (one stage each, independently testable):
- `evidence`: retrieved candidates -> evidence units with stable reference ids, citable
  passages and page provenance (context construction);
- `prompts`: the versioned system prompt, task instructions and request assembly;
- `llm`: the LLM client protocol, the Anthropic implementation and an offline stand-in;
- `answer`: parsing the model's free-text answer into status, claims and citations;
- `validate`: structural citation checks against the evidence and the database, plus a
  lexical support heuristic per claim;
- `tasks`: retrieval plans for the research capabilities;
- `conversation`: server-side conversation storage and follow-up rewriting;
- `orchestrator`: the end-to-end LangGraph workflow;
- `schema`: the response models returned by the API.
"""
