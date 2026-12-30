"""RAG-style retrieval pipeline.

For each (citation_context, full_text) pair:
    1. Split the full text into paragraphs.
    2. Encode the context and every paragraph with a SentenceTransformer.
    3. Retrieve the top-n paragraphs most similar to the context.
    4. Check whether the ground-truth evidence appears in the retrieved set.

The public entry point is `run_rag_retrieval`, which returns both the raw
retrieval results and the evidence-coverage metrics.
"""
from functools import lru_cache
import json5
from typing import List

import torch
# import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RETRIEVAL_MODELS = {
    "Jasper": "infgrad/Jasper-Token-Compression-600M",
    "Yuan":   "IEITYuan/Yuan-embedding-2.0-en",
}

# Separator used to split a full text into paragraphs.
# Adjust if your data uses a different marker (e.g. "\n\n").
PARAGRAPH_SEPARATOR = " paragraph "


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def get_retrieval_model(model_name: str) -> SentenceTransformer:
    """
    Load and cache a SentenceTransformer.

    The cache lives per-process, so a given model is loaded once even if
    `run_rag_retrieval` is called many times. The returned instance is
    *shared*, which means `encode_texts` moving it to a device affects the
    cached copy. That is fine for single-device experiments; if you need
    to toggle devices, wrap the call with a per-device cache key.
    """
    if model_name not in RETRIEVAL_MODELS:
        raise ValueError(
            f"Unknown retrieval model '{model_name}'. "
            f"Available: {list(RETRIEVAL_MODELS)}"
        )
    return SentenceTransformer(
        RETRIEVAL_MODELS[model_name], 
        trust_remote_code=True, 
        device="cuda" if torch.cuda.is_available() else "cpu"
        )


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_texts(model, texts: List[str], device, batch_size: int = 32) -> torch.Tensor:
    """
    Batch-encode a list of strings into L2-normalised embeddings.

    Returns:
        CPU tensor of shape [len(texts), hidden_dim].
        Empty list -> empty tensor of shape [0, hidden_dim].

    Notes:
        * Move the model to `device` and call `eval()` *once*, not per batch.
        * `normalize_embeddings=True` means the resulting vectors are unit
          length, so later `A @ B.T` is equivalent to a cosine similarity
          matrix -- no need to call `cosine_similarity` again.
        * Move each batch result to CPU immediately; the caller usually only
          needs them for indexing/sorting, and GPU memory stays bounded.
    """
    if not texts:
        return torch.empty(0, model.get_sentence_embedding_dimension())

    # One-time setup: move model + eval mode. Both are no-ops if already done.
    if str(model.device) != str(device):
        model = model.to(device)
    model.eval()

    embs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
        batch = texts[i:i + batch_size]
        emb = model.encode(
            batch,
            normalize_embeddings=True,
            device=str(device),
            convert_to_tensor=True,
        )
        embs.append(emb.cpu())
    return torch.cat(embs, dim=0)


# ---------------------------------------------------------------------------
# Paragraph splitting
# ---------------------------------------------------------------------------
def split_into_paragraphs(full_text: str) -> List[str]:
    """
    Split a full text into non-empty paragraphs.

    Robust to non-string inputs (returns []) and to blank chunks around the
    separator (they are dropped by `.strip()` + `if p.strip()`).
    """
    if not isinstance(full_text, str):
        return []
    return [p.strip() for p in full_text.split(PARAGRAPH_SEPARATOR) if p.strip()]


# ---------------------------------------------------------------------------
# Core: retrieve top-n paragraphs per context
# ---------------------------------------------------------------------------
def retrieve_top_n_per_context(
    citation_contexts: List[str],
    full_texts: List[str],
    model,
    device,
    *,
    top_n: int = 5,
    batch_size: int = 32,
) -> List[dict]:
    """
    Retrieve the top-n most similar paragraphs from each pair's own full text.

    Parameters
    ----------
    citation_contexts : list of N query strings
    full_texts        : list of N full texts, aligned with citation_contexts
    model / device    : SentenceTransformer + target device
    top_n             : number of paragraphs to return per context
    batch_size        : encoding batch size

    Returns
    -------
    list of N dicts, one per (context, full_text) pair:
        {
          "context":     str,
          "paragraphs":  List[str],   # up to top_n entries
          "scores":      List[float], # cosine similarity for each paragraph
          "n_available": int,         # paragraphs available in this full_text
        }

    Why not flatten everything and take one topk?
        Because each context is only comparable to *its own* full_text. Flattening
        would leak other pairs' paragraphs into the candidate pool. We keep them
        grouped and slice the embedding matrix accordingly.
    """
    if len(citation_contexts) != len(full_texts):
        raise ValueError(
            "citation_contexts and full_texts must have the same length "
            f"({len(citation_contexts)} vs {len(full_texts)})"
        )

    # 1. Split every full_texts a single batched encoding pass.
    groups: List[List[str]] = [split_into_paragraphs(ft) for ft in full_texts]
    flat_paragraphs: List[str] = [p for g in groups for p in g]

    # 2. Encode contexts and *all* paragraphs once each.
    ctx_embs  = encode_texts(model, citation_contexts, device, batch_size)  # [N, D]
    para_embs = encode_texts(model, flat_paragraphs,  device, batch_size)  # [sum_m, D]

    # 3. Slice paragraph embeddings per pair and take top-k.
    #    We track `offset` because `groups[i]` maps to para_embs[offset : offset+m].
    results: List[dict] = []
    offset = 0
    for i, paras in enumerate(groups):
        m = len(paras)
        if m == 0:
            results.append({
                "context": citation_contexts[i],
                "paragraphs": [], "scores": [], "n_available": 0,
            })
            continue

        para_subset = para_embs[offset:offset + m]           # [m, D]
        # Embeddings are L2-normalised -> dot product is cosine similarity.
        sims = (ctx_embs[i].unsqueeze(0) @ para_subset.T).squeeze(0)  # [m]
        k = min(top_n, m)                                    # clamp for short texts
        scores, idx = torch.topk(sims, k=k)

        results.append({
            "context": citation_contexts[i],
            "paragraphs": [paras[j] for j in idx.tolist()],
            "scores": scores.tolist(),
            "n_available": m,
        })
        offset += m

    return results


# ---------------------------------------------------------------------------
# Evidence coverage
# ---------------------------------------------------------------------------
import re
from typing import List, Optional, Set

# Sentence splitter: split after ., !, ?, or their CJK equivalents.
_SENT_SPLIT_RE = re.compile(r'(?<=[.!?。！？])\s+')


def split_sentences(text: str) -> List[str]:
    """Split a string into non-empty sentences on sentence-final punctuation."""
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]


def _tokenize(text: str) -> List[str]:
    """Lowercase word tokens (alphanumeric + underscore)."""
    return re.findall(r"\w+", text.lower())


def _normalize(text: str) -> str:
    """Lowercase + collapse whitespace, for substring matching."""
    return " ".join(text.lower().split())


def _token_recall(ev_tokens: Set[str], para_tokens: Set[str]) -> float:
    """
    Fraction of evidence tokens that also appear in the paragraph.
    Range [0, 1]; order-independent, so sentence reordering is fine.
    """
    if not ev_tokens:
        return 0.0
    return len(ev_tokens & para_tokens) / len(ev_tokens)

# ---------------------------------------------------------------------------
# Token-set coverage score (metric is configurable)
# ---------------------------------------------------------------------------
def _coverage_score(ev_tokens: Set[str], para_tokens: Set[str], metric: str) -> float:
    """
    Compute token-set overlap under a chosen formula.

    metric
        "recall"    -> |A ∩ B| / |A|        (how much of evidence is covered)
        "precision" -> |A ∩ B| / |B|        (how much of paragraph is evidence)
        "jaccard"   -> |A ∩ B| / |A ∪ B|    (symmetric; length-biased)
        "dice"      -> 2|A ∩ B| / (|A| + |B|)
    """
    if not ev_tokens:
        return 0.0
    inter = len(ev_tokens & para_tokens)
    if metric == "recall":
        return inter / len(ev_tokens)
    if metric == "precision":
        return inter / len(para_tokens) if para_tokens else 0.0
    if metric == "jaccard":
        union = len(ev_tokens | para_tokens)
        return inter / union if union else 0.0
    if metric == "dice":
        denom = len(ev_tokens) + len(para_tokens)
        return 2 * inter / denom if denom else 0.0
    raise ValueError(f"Unknown overall_metric: {metric}")


# ---------------------------------------------------------------------------
# Main check TO DO: Main check needs to be tested
# ---------------------------------------------------------------------------

def _extract_paragraphs(r) -> List[str]:
    """
    Normalise a `retrieved` item into a List[str] of paragraphs.

    Supported forms:
        - dict with "paragraphs" key        (original format)
        - str containing a JSON list        (serialised format)
        - str (single paragraph)            (fallback if not valid JSON)
        - list / tuple of strings           (already parsed)

    Raises TypeError for unsupported types so the caller sees the
    problem instead of silently producing garbage.
    """
    if isinstance(r, dict):
        paras = r.get("paragraphs", [])
    elif isinstance(r, str):
        try:
            parsed = json5.loads(r)
        except Exception:
            parsed = r  # not JSON -> treat the whole string as one paragraph
        if isinstance(parsed, list):
            paras = parsed
        else:
            paras = [parsed] if isinstance(parsed, str) else [str(parsed)]
    elif isinstance(r, (list, tuple)):
        paras = list(r)
    else:
        raise TypeError(
            f"Unsupported retrieved item type: {type(r).__name__}. "
            "Expected dict, str, or list of strings."
        )

    # Ensure every element is a string; drop None / non-string artefacts.
    return [p if isinstance(p, str) else str(p) for p in paras if p is not None]

def check_evidence_coverage(
    evidences: List[str],
    retrieved: List[dict] | List[str],
    *,
    sentence_token_recall: float = 0.5,
    paragraph_coverage: float = 0.5,
    overall_threshold: float = 0.5,
    overall_metric: str = "recall",
    stopwords: Optional[Set[str]] = None,
) -> List[dict]:
    """
    Check whether the retrieved paragraphs contain the ground-truth evidence.

    Two complementary notions of coverage:

    * Per-paragraph coverage (`best_coverage`)
        For each retrieved paragraph, the fraction of *evidence sentences*
        it contains (via verbatim substring or token recall). Best over
        all paragraphs.

    * Overall coverage (`overall_score`)
        Treating the top-n paragraphs as one bag of tokens, how much of
        the evidence is covered. Default metric is **recall**, because
        Jaccard / Dice are biased against a short evidence when the
        retrieved text is long (the usual situation for top-k retrieval).

    A hit is declared when either notion crosses its threshold
    (`paragraph_coverage` or `overall_threshold`), so the two rules cover
    different failure modes:
        - evidence fully inside one paragraph -> best_coverage fires
        - evidence spread across paragraphs   -> overall_score fires

    Parameters
    ----------
    evidences            : N evidence strings (aligned with `retrieved`)
    retrieved            : output of `retrieve_top_n_per_context`
    sentence_token_recall: token-recall threshold for a single evidence sentence
    paragraph_coverage   : fraction of evidence sentences a single paragraph must cover
    overall_threshold    : threshold for the merged-token coverage score
    overall_metric       : "recall" (default) | "precision" | "jaccard" | "dice"
    stopwords            : optional set of tokens to exclude before comparison
                           (recommended with "recall" to avoid function-word inflation)

    Returns
    -------
    list of N dicts:
        {
          # "context":          str,
          "hit":              bool,
          "matched_index":    int | None,
          "best_coverage":    float,     # best per-paragraph sentence coverage. Num of evidence sentences matched within a paragraph / total evidence sentences
          "overall_score":    float,     # merged-token coverage score
          "overall_metric":   str,       # which metric was used
          "n_evidence_sents": int,
          "per_paragraph": [
              {"index": int, "coverage": float,
               "token_recall": float, "matched_sentences": [int]}, ...
          ],
          "evidence":         str,
        }
    """
    if len(evidences) != len(retrieved):
        raise ValueError(
            "evidences and retrieved must have the same length "
            f"({len(evidences)} vs {len(retrieved)})"
        )

    def _tokens(text: str) -> Set[str]:
        """Tokenise and optionally drop stopwords."""
        toks = set(_tokenize(text))
        # print(_tokenize(text))
        # print(toks)
        if stopwords:
            toks -= stopwords
        return toks

    results = []
    for ev, r in zip(evidences, retrieved):
        # --- 0. Normalise the retrieved item to List[str] -------------------
        retrieved_paras = _extract_paragraphs(r)
        # --- 1. Sentence-level split of the evidence ---------------------
        ev_sents = split_sentences(ev)
        if not ev_sents:
            results.append({
                # "context": r["context"], 
                "hit": False, "matched_index": None,
                "best_coverage": 0.0, "overall_score": 0.0,
                "overall_metric": overall_metric, "n_evidence_sents": 0,
                "per_paragraph": [], "evidence": ev,
            })
            continue

        ev_sents_norm = [_normalize(s) for s in ev_sents]
        ev_sents_tokens = [set(_tokenize(s)) for s in ev_sents]
        ev_tokens_all = _tokens(ev)  # computed once, reused below

        # --- 2. Overall coverage (merged top-n paragraphs) ---------------
        merged_tokens = _tokens(" ".join(retrieved_paras))
        overall_score = _coverage_score(ev_tokens_all, merged_tokens, overall_metric)

        # --- 3. Per-paragraph coverage -----------------------------------
        per_para = []
        best_cov, best_idx = 0.0, None
        for pi, para in enumerate(retrieved_paras):
            para_norm = _normalize(para)
            para_sents = split_sentences(para) or [para]
            para_sent_tokens = [set(_tokenize(s)) for s in para_sents]
            para_all_tokens = _tokens(para)

            matched = []
            for ei, _ in enumerate(ev_sents):
                # (a) verbatim substring after normalisation
                if ev_sents_norm[ei] and ev_sents_norm[ei] in para_norm:
                    matched.append(ei)
                    continue
                # (b) sentence-level token recall
                ev_tok = ev_sents_tokens[ei]
                if max(
                    (_token_recall(ev_tok, pt) for pt in para_sent_tokens),
                    default=0.0,
                ) >= sentence_token_recall:
                    matched.append(ei)
                    continue
                # (c) paragraph-level fallback (evidence cut across sentences)
                if _token_recall(ev_tok, para_all_tokens) >= sentence_token_recall:
                    matched.append(ei)

            coverage = len(matched) / len(ev_sents)
            token_cov = _coverage_score(ev_tokens_all, para_all_tokens, "recall")
            per_para.append({
                "index": pi,
                "coverage": coverage,
                "token_recall": token_cov,
                "matched_sentences": matched,
            })
            if coverage > best_cov:
                best_cov, best_idx = coverage, pi

        # --- 4. Combined hit decision ------------------------------------
        hit = (
            best_cov >= paragraph_coverage
            or overall_score >= overall_threshold
        )

        results.append({
            # "context": 'r["context"]', # r or r["context"]
            "hit": hit,
            "matched_index": best_idx if hit else None,
            "best_coverage": best_cov,
            "overall_score": overall_score,
            "overall_metric": overall_metric,
            "n_evidence_sents": len(ev_sents),
            "per_paragraph": per_para,
            "evidence": ev,
        })

    return results


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------
def run_rag_retrieval(
    citation_contexts: List[str],
    full_texts: List[str],
    evidences: List[str],
    model_name: str,
    *,
    top_n: int = 5,
    batch_size: int = 32,
    sentence_token_recall: float = 0.85,
    paragraph_coverage: float = 0.8,
) -> dict:
    """
    End-to-end retrieval + evidence coverage.

    Args:
        citation_contexts : N query strings
        full_texts        : N full texts, aligned with the contexts
        evidences         : N ground-truth evidence strings
        model_name        : key in RETRIEVAL_MODELS
        top_n             : paragraphs to retrieve per context
        batch_size        : encoding batch size
        sentence_token_recall: token-recall threshold for a single evidence sentence
        paragraph_coverage   : fraction of evidence sentences a paragraph must cover

    Returns
    -------
    {
      "retrieved":   [ ... ],   # from retrieve_top_n_per_context
      "coverage":    [ ... ],   # from check_evidence_coverage
      "hit_rate":    float,     # fraction of pairs whose evidence was found
      "recall_at_k": float,     # alias of hit_rate (1 evidence per pair)
    }
    """
    if not (len(citation_contexts) == len(full_texts) == len(evidences)):
        raise ValueError(
            "citation_contexts, full_texts, and evidences must be aligned "
            f"({len(citation_contexts)}, {len(full_texts)}, {len(evidences)})"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_retrieval_model(model_name)

    retrieved = retrieve_top_n_per_context(
        citation_contexts, full_texts, model, device,
        top_n=top_n, batch_size=batch_size,
    )
    coverage = check_evidence_coverage(
        evidences, retrieved,
        sentence_token_recall=sentence_token_recall,
        paragraph_coverage=paragraph_coverage,
    )

    hit_rate = (
        sum(c["hit"] for c in coverage) / len(coverage) if coverage else 0.0
    )
    return {
        "retrieved":   retrieved,
        "coverage":    coverage,
        "hit_rate":    hit_rate,
        "recall_at_k": hit_rate,
    }

# ---------------------------------------------------------------------------
# Incremental update for TSV files
# ---------------------------------------------------------------------------
def incremental_retrieval_update(
    old_tsv: str,
    new_tsv: str,
    output_tsv: str,
    model_name: str,
    *,
    top_n: int = 5,
    batch_size: int = 32,
    save_every: int = 50,
) -> pd.DataFrame:
    """
    Re-run retrieval only for rows where `Retrieved_top5 == "[]"` and
    `Category != "No Evidence"`; keep everything else from the old TSV.

    Assumptions
    -----------
    * `Citation_context` is unique in both files.
    * An empty retrieval is stored exactly as the string "[]".
    """
    old_df = pd.read_csv(old_tsv, sep="\t").apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    new_df = pd.read_csv(new_tsv, sep="\t").apply(lambda x: x.str.strip() if x.dtype == "object" else x)

    # 1. Which rows still need retrieval?
    needs_mask = (
        (old_df["Category"] != "No Evidence")
        & (old_df["Retrieved_top5"] == "[]")
    )
    needs_idx = old_df.index[needs_mask]
    print(f"Rows needing completion: {len(needs_idx)} / {len(old_df)}")

    if len(needs_idx) == 0:
        old_df.to_csv(output_tsv, sep="\t", index=False)
        return old_df

    # 2. Align with the new TSV: Citation_context -> Full_text.
    full_text_map = dict(zip(new_df["Citation_context"], new_df["full_text"]))

    contexts, full_texts, evidences, old_indices = [], [], [], []
    n_missing = 0
    for idx in needs_idx:
        ctx = old_df.at[idx, "Citation_context"]
        ft = full_text_map.get(ctx)
        if not isinstance(ft, str) or not ft.strip():
            n_missing += 1
            continue
        contexts.append(ctx)
        full_texts.append(ft)
        evidences.append(old_df.at[idx, "Evidence"])
        old_indices.append(idx)

    print(f"Will re-run: {len(contexts)} (skipped {n_missing}: missing/empty full_text)")

    if not contexts:
        old_df.to_csv(output_tsv, sep="\t", index=False)
        return old_df

    # 3. Retrieve only for the missing subset.
    result = run_rag_retrieval(
        contexts, full_texts, evidences, model_name,
        top_n=top_n, batch_size=batch_size,
    )

    # 4. Write results back.
    for i, old_idx in enumerate(old_indices):
        retrieved = result["retrieved"][i]
        coverage = result["coverage"][i]

        old_df.at[old_idx, "Retrieved_top5"] = json5.dumps(
            retrieved["paragraphs"]
        )
        for col, val in {
            "Hit": coverage["hit"],
            "Best_coverage": coverage["best_coverage"],
            "Overall_score": coverage["overall_score"],
            "Matched_index": coverage["matched_index"],
            "Per_paragraph": json5.dumps(
                coverage["per_paragraph"]
            ),
        }.items():
            if col in old_df.columns:
                old_df.at[old_idx, col] = val

        if save_every and (i + 1) % save_every == 0:
            old_df.to_csv(output_tsv, sep="\t", index=False)
            print(f"  saved {i + 1}/{len(contexts)}")

    old_df.to_csv(output_tsv, sep="\t", index=False)
    print(f"Done: {output_tsv}")
    return old_df

old_tsv = "Dataset/Yuan_retrieved.tsv"
new_tsv = "../Lrec/qasper/qasper_try.tsv"
output_tsv = "Dataset/Yuan_retrieved_1.tsv"
incremental_retrieval_update(old_tsv, new_tsv, output_tsv, model_name="Yuan")

"""
little_test() is a simple test function that runs the RAG retrieval pipeline on a small dataset. 
It reads a TSV file containing citation contexts, full texts, and evidence, and then calls 
the run_rag_retrieval function with specified parameters. The results, including the 
retrieved paragraphs and coverage metrics, are saved to a new TSV file. The function also prints 
the overall hit rate of the retrieval process.
"""
def little_test():
    df_test = pd.read_csv("Dataset/try.tsv", sep="\t", encoding="utf-8")
    citation_contexts = df_test["Citation_context"].tolist()
    full_texts = df_test["full_text"].tolist()
    evidences = df_test["Evidence"].tolist()

    results = run_rag_retrieval(
        citation_contexts=citation_contexts,
        full_texts=full_texts,
        evidences=evidences,
        model_name="Yuan",
        top_n=5,
        batch_size=32,
        sentence_token_recall=0.6,
        paragraph_coverage=0.6
    )
    print(f'The over-all hit-rate: {str(results["hit_rate"])}')

    retrieved = results["retrieved"] # list that contains dicts of retrieved paragraphs
    hit_information = results["coverage"] # list that contains dicts of golden evidence hit rate information
    df_test["Retrieved_top5"] = [dict_paragraph["paragraphs"] for dict_paragraph in retrieved]
    df_test["Retrieved_best_hit_rate"] = [str(hit_rate["best_coverage"]) for hit_rate in hit_information]
    df_test["Retrieved_overall_coverage"] = [str(hit_rate["overall_score"]) for hit_rate in hit_information]
    df_test["Retrieved_best_para"] = [retrieved[id_pair]["paragraphs"][hit_rate["matched_index"]] if hit_rate["matched_index"] else None for id_pair, hit_rate in enumerate(hit_information)]
    df_test = df_test.drop(columns = ["full_text"])
    df_test.to_csv("Dataset/Yuan_retrieved_1.tsv", sep="\t", encoding="utf-8", index=False)
    json5.dump(hit_information, open("Dataset/Detailed_retrieval/Yuan_retrieved_coverage.json", "w"), indent=4)

# little_test()

def add_coverage_info():
    df_test = pd.read_csv("Dataset/Jasper_retrieved.tsv", sep="\t", encoding="utf-8")
    retrieved = df_test["Retrieved_top5"].tolist()
    evidences = df_test["Evidence"].tolist()

    coverage_dict = check_evidence_coverage(
        evidences, retrieved
    )

    # df_test["Retrieved_overall_coverage"] = [str(hit_rate["overall_score"]) for hit_rate in coverage_dict]
    # df_test.to_csv("Dataset/Yuan_retrieved.tsv", sep="\t", encoding="utf-8", index=False)
    json5.dump(coverage_dict, open("Dataset/Detailed_retrieval/Jasper_retrieved_coverage.json", "w"), indent=4)
    print(sum(c["hit"] for c in coverage_dict) / len(coverage_dict) if coverage_dict else 0.0)

# add_coverage_info()
