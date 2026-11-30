"""
embedding_engine.py
===================
AI Embedding Engine for the EDXSO School Influencer Discovery Tool.
Generates dense vector embeddings using Sentence Transformers (all-MiniLM-L6-v2)
and computes semantic cosine similarity across candidate biographies.
Includes in-memory embedding caching, latency logging, and a graceful TF-IDF fallback.
"""

import hashlib
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from config import get_settings
from logger_config import setup_logger

logger = setup_logger("embedding_engine")

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_NAME = get_settings()["embedding_model"]
_INITIAL_MODEL_NAME = MODEL_NAME
_MODEL = None
_LOADED_MODEL_NAME: Optional[str] = None
_CACHE: Dict[str, np.ndarray] = {}
_FALLBACK_MODE = False


def get_configured_model_name() -> str:
    """Return active configured embedding model name."""
    if MODEL_NAME != _INITIAL_MODEL_NAME:
        return MODEL_NAME
    return get_settings().get("embedding_model", DEFAULT_MODEL_NAME)


def reset_engine_state() -> None:
    """Reset cached model, embeddings, and fallback flag (primarily for tests)."""
    global _MODEL, _LOADED_MODEL_NAME, _FALLBACK_MODE
    _MODEL = None
    _LOADED_MODEL_NAME = None
    _FALLBACK_MODE = False
    _CACHE.clear()


def get_model():
    """Lazy-load and cache the SentenceTransformer model instance."""
    global _MODEL, _LOADED_MODEL_NAME, _FALLBACK_MODE
    target_model = get_configured_model_name()
    if _LOADED_MODEL_NAME is not None and _LOADED_MODEL_NAME != target_model:
        _MODEL = None
        _CACHE.clear()
        _FALLBACK_MODE = False

    if _MODEL is None and not _FALLBACK_MODE:
        start_time = time.time()
        try:
            from sentence_transformers import SentenceTransformer
            _MODEL = SentenceTransformer(target_model)
            _LOADED_MODEL_NAME = target_model
            load_time = round((time.time() - start_time) * 1000, 2)
            logger.info("Loaded SentenceTransformer model '%s' in %.2f ms", target_model, load_time)
        except Exception as exc:
            logger.warning(
                "Could not initialize SentenceTransformer (%s). Activating TF-IDF fallback: %s",
                target_model,
                exc,
            )
            _FALLBACK_MODE = True
    return _MODEL


def get_engine_status() -> Dict[str, Any]:
    """Return live embedding backend status for diagnostics."""
    target_model = get_configured_model_name()
    if _FALLBACK_MODE:
        return {
            "model_name": "TF-IDF Fallback (512-dim)",
            "configured_model": target_model,
            "mode": "TF-IDF Fallback",
            "fallback_active": True,
            "dimensions": 512,
            "cache_entries": len(_CACHE),
        }
    if _MODEL is not None:
        dims = 384
        dim_fn = getattr(_MODEL, "get_sentence_embedding_dimension", None)
        if callable(dim_fn):
            try:
                dims = int(dim_fn())
            except Exception:
                dims = 384
        return {
            "model_name": target_model.split("/")[-1],
            "configured_model": target_model,
            "mode": "Transformer Active",
            "fallback_active": False,
            "dimensions": dims,
            "cache_entries": len(_CACHE),
        }
    return {
        "model_name": target_model.split("/")[-1],
        "configured_model": target_model,
        "mode": "Transformer Ready (Lazy)",
        "fallback_active": False,
        "dimensions": 384,
        "cache_entries": len(_CACHE),
    }


def create_profile_text(profile: Union[Dict[str, Any], Any]) -> str:
    """
    Combine candidate professional attributes into a rich descriptive text
    representation for semantic embedding generation.
    """
    if hasattr(profile, "to_dict"):
        p = profile.to_dict()
    elif isinstance(profile, dict):
        p = profile
    else:
        p = dict(profile)

    name = p.get("name", "")
    current_role = p.get("current_role", "")
    org = p.get("organisation", "")
    location = p.get("location", "")
    bio = p.get("biography", "")
    past = p.get("past_roles", "")
    school_exp = p.get("school_experience", "")

    tags = p.get("professional_tags", "")
    if isinstance(tags, list):
        tags_str = ", ".join(tags)
    else:
        tags_str = str(tags)

    return (
        f"Professional: {name}. "
        f"Current Role: {current_role} at {org}. "
        f"Location: {location}. "
        f"Professional Background: {bio} "
        f"Previous Positions: {past}. "
        f"School Education Experience: {school_exp}. "
        f"Expertise Tags: {tags_str}."
    ).strip()


def _hash_text(text: str) -> str:
    """Compute sha256 hash of text for caching."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate_embeddings(texts: List[str]) -> np.ndarray:
    """
    Generate normalized dense vector embeddings for a list of text strings.
    Utilizes in-memory caching for previously encoded strings when the
    transformer backend is active.
    """
    global _FALLBACK_MODE
    if not texts:
        return np.empty((0, 0), dtype=float)

    start_time = time.time()
    model = get_model()

    if model is None or _FALLBACK_MODE:
        vecs = _tfidf_fallback_encode(texts, texts)
        elapsed_ms = round((time.time() - start_time) * 1000, 2)
        logger.debug(
            "TF-IDF fallback embeddings: %d encoded in %.2f ms",
            len(texts),
            elapsed_ms,
        )
        return vecs

    needed_indices = []
    needed_texts = []
    embeddings_list: List[Optional[np.ndarray]] = [None] * len(texts)
    cache_hits = 0

    for i, t in enumerate(texts):
        h = _hash_text(t)
        if h in _CACHE:
            embeddings_list[i] = _CACHE[h]
            cache_hits += 1
        else:
            needed_indices.append(i)
            needed_texts.append(t)

    if needed_texts:
        try:
            new_vecs = model.encode(needed_texts, normalize_embeddings=True)
            if not isinstance(new_vecs, np.ndarray):
                new_vecs = np.array(new_vecs)
            for idx, text, vec in zip(needed_indices, needed_texts, new_vecs):
                _CACHE[_hash_text(text)] = vec
                embeddings_list[idx] = vec
        except Exception as e:
            logger.warning("Encoding failed with transformer: %s. Using TF-IDF fallback.", e)
            _FALLBACK_MODE = True
            return _tfidf_fallback_encode(texts, texts)

    elapsed_ms = round((time.time() - start_time) * 1000, 2)
    logger.debug(
        "Embeddings: %d total, %d cache hits, %d newly encoded in %.2f ms",
        len(texts),
        cache_hits,
        len(needed_texts),
        elapsed_ms,
    )

    return np.array(embeddings_list)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _tfidf_fallback_encode(needed_texts: List[str], all_corpus: List[str]) -> np.ndarray:
    """Graceful fallback vectorizer using TF-IDF when transformer is unavailable."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=512)
    try:
        vectorizer.fit(all_corpus)
        vecs = vectorizer.transform(needed_texts).toarray()
    except ValueError:
        return np.zeros((len(needed_texts), 1), dtype=float)
    return _normalize_rows(vecs)


def _tfidf_similarity(reference_text: str, candidate_texts: List[str]) -> np.ndarray:
    """Compute TF-IDF cosine similarity in a single shared feature space."""
    corpus = [reference_text] + candidate_texts
    vecs = _tfidf_fallback_encode(corpus, corpus)
    ref_vec = vecs[0]
    cand_vecs = vecs[1:]
    return np.clip(np.dot(cand_vecs, ref_vec), 0.0, 1.0)


def calculate_similarity(reference_text: str, candidate_texts: List[str]) -> np.ndarray:
    """
    Compute cosine similarity between a reference profile description
    and a list of candidate profile descriptions.

    Returns:
        1D numpy array of similarity scores in [0.0, 1.0].
    """
    if not candidate_texts:
        return np.array([], dtype=float)

    start_time = time.time()
    model = get_model()

    if model is None or _FALLBACK_MODE:
        clipped = _tfidf_similarity(reference_text, candidate_texts)
    else:
        ref_vec = generate_embeddings([reference_text])[0]
        cand_vecs = generate_embeddings(candidate_texts)
        if _FALLBACK_MODE or cand_vecs.ndim != 2 or cand_vecs.shape[1] != ref_vec.shape[0]:
            clipped = _tfidf_similarity(reference_text, candidate_texts)
        else:
            similarities = np.dot(cand_vecs, ref_vec)
            clipped = np.clip(similarities, 0.0, 1.0)

    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    logger.info(
        "Semantic similarity computed for %d candidates in %.2f ms (min=%.3f, mean=%.3f, max=%.3f)",
        len(candidate_texts),
        elapsed_ms,
        float(clipped.min()) if len(clipped) else 0.0,
        float(clipped.mean()) if len(clipped) else 0.0,
        float(clipped.max()) if len(clipped) else 0.0,
    )

    return clipped
