"""Local baseline retrieval plus an independently accepted custom neural model.

TF-IDF is a statistical baseline, never a trained neural model. No pretrained
models or external AI services are loaded by this production search path.
"""
from __future__ import annotations
import logging
from pathlib import Path
from decisions.smart_search_v17 import RankedResult, rank_records, factual_text, tokens

LOG = logging.getLogger(__name__)


def default_model_dir():
    from legal_ai.custom_service import model_directory
    return model_directory()



def available_engines():
    try:
        import sklearn  # noqa: F401
        tfidf = True
    except ImportError:
        tfidf = False
    return {'tfidf': tfidf, 'lexical': True}


def rank_hybrid(query, records, *, article='', event='', limit=40, model_dir=None):
    """Only rank supplied candidates; scores are ranking points, not confidence.

    Metadata-only documents can match identifiers or explicit filters, but receive
    no factual-similarity contribution. Neural retrieval is enabled only when its
    checkpoint passes the custom engine's real-data evaluation gate.
    """
    records = list(records)[:3000]
    lexical = rank_records(query, records, article=article, event=event, max_results=3000)
    if not (query or event):
        return lexical[:limit], 'Сортування за фільтрами'
    if not query.strip():
        return lexical[:limit], 'Правила та пошукові ознаки (baseline)'
    eligible = []
    for record in records:
        if article:
            from decisions.preliminary_search import article_matches
            if not article_matches(getattr(record, 'article', ''), article):
                continue
        body = factual_text(record)
        if body:
            eligible.append((record, body[:7000]))
    base_by_id = {id(hit.record): hit for hit in lexical}
    label = 'Правила та пошукові ознаки (baseline)'
    if eligible:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import linear_kernel
            vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), max_features=16000, sublinear_tf=True, norm='l2')
            vectors = vectorizer.fit_transform([query] + [body for _, body in eligible])
            similarities = linear_kernel(vectors[0:1], vectors[1:]).ravel()
            for (record, _), similarity in zip(eligible, similarities):
                prior = base_by_id.get(id(record))
                points = round(float(similarity) * 70)
                if points < 6 and (prior.score if prior else 0) < 12:
                    continue
                reasons = list(prior.reasons if prior else [])
                if points >= 6:
                    reasons.append('Текстова подібність TF-IDF (статистичний baseline)')
                base_by_id[id(record)] = RankedResult(record, (prior.score if prior else 0) + points, tuple(dict.fromkeys(reasons))[:4], False)
            label = 'TF-IDF + правила (статистичний baseline)'
        except (ImportError, ValueError, MemoryError, TypeError) as exc:
            LOG.info('TF-IDF unavailable; lexical baseline: %s', type(exc).__name__)
    # Every candidate can be retrieved by the neural encoder, including documents
    # that the lexical baseline did not select. It does not merely rerank top hits.
    if model_dir and eligible:
        try:
            from jurimetrics_ai.custom_engine.inference import rank_candidates
            neural = rank_candidates(query, [(str(i), text) for i, (_, text) in enumerate(eligible)], model_dir)
            neural_added = False
            for rank, (identifier, similarity) in enumerate(neural):
                try:
                    record = eligible[int(identifier)][0]
                except (ValueError, TypeError, IndexError):
                    continue
                if float(similarity) <= 0:
                    continue
                prior = base_by_id.get(id(record))
                points = round(40 * 61 / (61 + rank))
                reasons = tuple(prior.reasons if prior else ()) + ('Власний навчений encoder; відносний ранг, не ймовірність',)
                base_by_id[id(record)] = RankedResult(record, (prior.score if prior else 0) + points, reasons[:4], False)
                neural_added = True
            if neural_added:
                label += ' + власний JuriMetrics Neural Engine'
        except (ImportError, OSError, ValueError, TypeError, RuntimeError) as exc:
            LOG.warning('Custom neural inference unavailable; baseline retained: %s', type(exc).__name__)
    result = sorted(base_by_id.values(), key=lambda hit: (-hit.score, str(getattr(hit.record, 'case_number', ''))))
    if result:
        floor = max(8, int(result[0].score * 0.34))
        query_tokens = tokens(query)
        lexical_ids = {id(hit.record) for hit in lexical if hit.score >= 8 and
            len(query_tokens & tokens(factual_text(hit.record))) / max(1, len(tokens(factual_text(hit.record)))) >= 0.5}
        result = [hit for hit in result if hit.score >= floor or id(hit.record) in lexical_ids]
    return result[:max(1, min(3000, limit))], label
