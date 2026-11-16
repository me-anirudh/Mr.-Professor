"""Exploratory research-domain analysis.

Two kinds of output, kept separate in every report:
- *verified*: arXiv registry categories, and literal string matches of curated term lists
  (a match proves the string occurs, not that the paper is "about" it);
- *inferred*: unsupervised TF-IDF + KMeans clusters and their top terms.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score

from rag_papers.profiling.duplicates import normalize_text

RANDOM_STATE = 42
# Words of 3+ letters (hyphens allowed); excludes numbers and single letters.
WORD_TOKENS = r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b"

# Curated, case-sensitive-where-needed patterns. Counted as document frequency.
MODEL_FAMILIES = {
    "GPT (OpenAI)": r"\bGPT-?(?:2|3|3\.5|4|4o|4\.1|5|oss)\b|\bChatGPT\b|\bo[134](?:-mini)?\b",
    "Claude (Anthropic)": r"\bClaude\b",
    "Gemini/PaLM (Google)": r"\bGemini\b|\bPaLM\b|\bGemma\b",
    "Llama (Meta)": r"\bLla[Mm][Aa]\b|\bLlama-?\d",
    "Mistral/Mixtral": r"\bMi[sx]tral\b",
    "Qwen (Alibaba)": r"\bQwen\b",
    "DeepSeek": r"\bDeepSeek\b",
    "Vicuna": r"\bVicuna\b",
    "BERT family": r"\bBERT\b|\bRoBERTa\b",
    "Phi (Microsoft)": r"\bPhi-\d",
}
ORGANISATIONS = {
    "OpenAI": r"\bOpenAI\b",
    "Anthropic": r"\bAnthropic\b",
    "Google DeepMind": r"\bDeepMind\b",
    "Google": r"\bGoogle\b",
    "Meta": r"\bMeta AI\b|\bMeta\b",
    "Microsoft": r"\bMicrosoft\b",
    "NIST": r"\bNIST\b",
    "UK AISI": r"\bAI Security Institute\b|\bAISI\b",
    "EU (AI Act)": r"\bEU AI Act\b|\bAI Act\b",
}
BENCHMARKS = {
    "AdvBench": r"\bAdvBench\b",
    "HarmBench": r"\bHarmBench\b",
    "JailbreakBench": r"\bJailbreakBench\b",
    "StrongREJECT": r"\bStrongREJECT\b",
    "XSTest": r"\bXSTest\b",
    "SORRY-Bench": r"\bSORRY-?Bench\b",
    "WildJailbreak": r"\bWildJailbreak\b",
    "Do-Not-Answer": r"\bDo-?Not-?Answer\b",
    "SALAD-Bench": r"\bSALAD-?Bench\b",
    "BeaverTails": r"\bBeaverTails\b",
    "PKU-SafeRLHF": r"\bPKU-SafeRLHF\b",
    "HH-RLHF (Anthropic)": r"\bHH-RLHF\b|\bAnthropic HH\b|Helpful and Harmless",
    "TruthfulQA": r"\bTruthfulQA\b",
    "RealToxicityPrompts": r"\bRealToxicityPrompts\b",
    "ToxiGen": r"\bToxi[Gg]en\b",
    "BBQ": r"\bBBQ\b",
    "WMDP": r"\bWMDP\b",
    "MMLU": r"\bMMLU\b",
    "GSM8K": r"\bGSM8K\b",
    "HumanEval": r"\bHumanEval\b",
    "MT-Bench": r"\bMT-?Bench\b",
    "AlpacaEval": r"\bAlpacaEval\b",
    "AgentDojo": r"\bAgentDojo\b",
    "InjecAgent": r"\bInjecAgent\b",
    "CyberSecEval": r"\bCyberSecEval\b",
    "SWE-bench": r"\bSWE-?bench\b",
    "ImageNet": r"\bImageNet\b",
    "CIFAR": r"\bCIFAR-?10{0,2}\b",
    "MuJoCo": r"\bMuJoCo\b",
    "Atari": r"\bAtari\b",
}
METHODS = {
    "RLHF": r"\bRLHF\b|reinforcement learning from human feedback",
    "RLAIF / Constitutional AI": r"\bRLAIF\b|constitutional AI",
    "DPO / preference optimisation": r"\bDPO\b|direct preference optimi[sz]ation",
    "PPO": r"\bPPO\b",
    "Supervised fine-tuning": r"\bSFT\b|supervised fine-?tuning",
    "LoRA / PEFT": r"\bLoRA\b|\bPEFT\b",
    "Red teaming": r"red[- ]teaming",
    "Jailbreak attacks": r"\bjailbreak",
    "Prompt injection": r"prompt injection",
    "Adversarial examples/training": r"adversarial (?:example|training|attack|perturbation)",
    "Backdoor / data poisoning": r"\bbackdoor|data poisoning",
    "Machine unlearning": r"\bunlearning\b",
    "Interpretability (probing/SAE/circuits)": r"interpretabilit|sparse autoencoder|\bSAEs?\b|"
    r"linear prob|mechanistic",
    "Activation steering / representation engineering": r"activation steering|steering vector|"
    r"representation engineering",
    "Reward modelling / reward hacking": r"reward model|reward hacking",
    "Scalable oversight / debate": r"scalable oversight|\bdebate\b",
    "Chain-of-thought monitoring": r"chain[- ]of[- ]thought",
    "LLM-as-a-judge": r"LLM[- ]as[- ]a[- ]judge|GPT-4 (?:as a )?judge|judge model",
    "Human evaluation / user study": r"human evaluation|user study|human annotator",
    "Watermarking": r"\bwatermark",
    "Differential privacy": r"differential(?:ly)? privacy|differentially private",
    "Federated learning": r"federated learning",
    "Formal verification": r"formal verification|formally verif",
    "Retrieval-augmented generation": r"retrieval[- ]augmented|\bRAG\b",
    "Multi-agent / tool-using agents": r"multi-agent|tool use|agentic",
    "Dangerous capability evals (CBRN/cyber)": r"\bCBRN\b|bioweapon|dangerous capabilit|"
    r"cyber-?offense|uplift",
}
EXTRA_STOP = {
    "et",
    "al",
    "fig",
    "figure",
    "table",
    "section",
    "appendix",
    "arxiv",
    "preprint",
    "https",
    "http",
    "com",
    "org",
    "doi",
    "pp",
    "vol",
    "proceedings",
    "conference",
    "use",
    "used",
    "using",
    "results",
    "result",
    "paper",
    "work",
    "shown",
    "show",
    "shows",
    "based",
    "approach",
    "method",
    "methods",
    "model",
    "models",
    "llm",
    "llms",
    "large",
    "language",
    "et al",
    "ai",
}


def body_before_references(text: str) -> str:
    """Drop everything after the last bibliography heading (reference lists add noise)."""
    matches = list(re.finditer(r"\n\s*(?:\d+\.?\s*)?(?:references|bibliography)\s*\n", text, re.I))
    return text[: matches[-1].start()] if matches else text


def doc_frequency(texts: dict[str, str], patterns: dict[str, str]) -> list[dict]:
    compiled = {k: re.compile(v) for k, v in patterns.items()}
    rows = []
    for name, pat in compiled.items():
        docs = sorted(i for i, t in texts.items() if pat.search(t))
        rows.append({"term": name, "documents": len(docs), "examples": docs[:5]})
    return sorted(rows, key=lambda r: -r["documents"])


def candidate_benchmarks(texts: dict[str, str], min_docs: int = 3) -> list[dict]:
    """Auto-discovered names directly preceding 'benchmark'/'dataset' (inferred, unvetted)."""
    pat = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\s+(?:benchmark|dataset)s?\b")
    df: Counter[str] = Counter()
    for t in texts.values():
        df.update({m for m in pat.findall(t) if len(m) > 2})
    generic = {
        "The",
        "This",
        "Our",
        "These",
        "Each",
        "Both",
        "New",
        "Safety",
        "Benchmark",
        "Dataset",
        "Existing",
        "Public",
        "Standard",
        "Large",
        "Several",
        "Various",
    }
    return [
        {"name": k, "documents": v}
        for k, v in df.most_common(80)
        if v >= min_docs and k not in generic
    ][:40]


def top_phrases(texts: dict[str, str], n: int = 40) -> list[dict]:
    """Most widespread bigrams/trigrams by document frequency (stop words removed)."""
    vec = TfidfVectorizer(
        ngram_range=(2, 3),
        min_df=5,
        max_df=0.9,
        stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP),
        token_pattern=WORD_TOKENS,
    )
    x = vec.fit_transform([normalize_text(t) for t in texts.values()])
    df = np.asarray((x > 0).sum(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = np.argsort(-df)[:n]
    return [{"phrase": terms[i], "documents": int(df[i])} for i in order]


def cluster(texts: dict[str, str], titles: dict[str, str], k_range=range(6, 15)) -> dict:
    """TF-IDF + KMeans; k chosen by silhouette. Output is *inferred*, not metadata."""
    ids = sorted(texts)
    k_range = [k for k in k_range if 2 <= k < len(ids)]
    if not k_range:
        return {
            "method": "skipped: too few documents to cluster",
            "silhouette_by_k": {},
            "chosen_k": 0,
            "clusters": [],
        }
    vec = TfidfVectorizer(
        max_df=0.6,
        min_df=3,
        sublinear_tf=True,
        max_features=20000,
        stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP),
        token_pattern=WORD_TOKENS,
        ngram_range=(1, 2),
    )
    x = vec.fit_transform([normalize_text(texts[i]) for i in ids])
    scores = {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(x)
        scores[k] = float(silhouette_score(x, labels, metric="cosine", random_state=RANDOM_STATE))
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(x)
    terms = vec.get_feature_names_out()
    clusters = []
    for c in range(best_k):
        members = [ids[j] for j in np.where(km.labels_ == c)[0]]
        centroid = km.cluster_centers_[c]
        top = [terms[t] for t in np.argsort(-centroid)[:12]]
        sims = (x[[ids.index(m) for m in members]] @ centroid).ravel()
        rep = [members[j] for j in np.argsort(-np.asarray(sims))[:4]]
        clusters.append(
            {
                "cluster": c,
                "size": len(members),
                "top_terms": top,
                "representative": [{"id": r, "title": titles.get(r)} for r in rep],
                "members": members,
            }
        )
    clusters.sort(key=lambda c: -c["size"])
    return {
        "method": "TF-IDF (1-2 grams, sublinear) + KMeans, k by cosine silhouette",
        "silhouette_by_k": {str(k): round(v, 4) for k, v in scores.items()},
        "chosen_k": best_k,
        "clusters": clusters,
    }
