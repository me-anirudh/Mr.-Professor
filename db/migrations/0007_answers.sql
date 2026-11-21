-- 0007: answer storage (Phase 6).
--
-- 0001 created conversations, messages, answer_citations and retrieval_traces. Phase 6
-- stores the structured answer with each assistant message, and the standalone (rewritten)
-- question and task with each turn, so a conversation can be inspected and replayed and
-- follow-up rewriting is auditable. Conversation state stays in these tables, separate
-- from the research corpus (documents, chunks, blocks, embeddings).

ALTER TABLE messages
    ADD COLUMN task                text,
    ADD COLUMN standalone_question text,     -- retrieval query actually used (user turns)
    ADD COLUMN status              text
        CHECK (status IS NULL OR status IN ('answered', 'partial', 'insufficient',
                                            'refused', 'error')),
    ADD COLUMN answer              jsonb;    -- AnswerOut (claims, citations, validation)

-- One row per citation shown (verified = all structural checks passed) or rejected
-- (verified = false; problems in verification).
ALTER TABLE answer_citations
    ADD COLUMN source_id text;

CREATE INDEX retrieval_traces_message ON retrieval_traces (message_id);
