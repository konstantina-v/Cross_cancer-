"""
Shared clinical-text cleaning, used by every text model.

1. Sentence censoring (applied once to the notes, before any text model):
   sentences that state the outcome or the tumour stage are removed, so the
   models cannot learn the outcome from text that names it directly. A
   sentence is removed if it matches any pattern in config.yaml
   (text_censoring.sentence_patterns).

2. Year and date removal (TF-IDF only): four-digit years 1900-2099 and full
   dates (e.g. 2014-03-12, 12/03/2014, 12.03.14, 20140312) are removed before
   tokenisation, so they never enter the TF-IDF vocabulary. Removing them from
   the text, not only from the vocabulary, also stops a date such as
   2014-03-12 from leaving the pieces "03" and "12" behind.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer

from src.common.pipeline_common import load_config

_config = load_config()


# =============================================================================
# 1. Sentence censoring
# =============================================================================

CENSOR_PATTERNS = [re.compile(p) for p in _config["text_censoring"]["sentence_patterns"]]

# A sentence ends at . ! or ? followed by whitespace, or at a line break.
# The split keeps each sentence's leading whitespace, so joining the pieces
# gives back the original text exactly, and a pattern that needs a space
# before a token (such as a TNM stage " T2") sees the same characters it
# would see in the full note.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])(?=\s)|(?=\n)")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_BOUNDARY.split(text) if s]


def censor_text(text: str) -> tuple[str, int]:
    """Remove every sentence matching a censoring pattern.

    Returns the censored text (stripped) and the number of sentences removed.
    """
    kept, removed = [], 0
    for sentence in split_sentences(text):
        if any(p.search(sentence) for p in CENSOR_PATTERNS):
            removed += 1
        else:
            kept.append(sentence)
    return "".join(kept).strip(), removed


# =============================================================================
# 2. Year and date removal for TF-IDF
# =============================================================================

_YEAR = r"(?:19|20)\d{2}"
_MONTH = r"(?:0?[1-9]|1[0-2])"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_SEP = r"[-/.]"

DATE_PATTERNS = [
    re.compile(rf"\b{_YEAR}{_SEP}{_MONTH}{_SEP}{_DAY}\b"),               # 2014-03-12
    re.compile(rf"\b{_DAY}{_SEP}{_MONTH}{_SEP}(?:{_YEAR}|\d{{2}})\b"),   # 12/03/2014, 12.03.14
    re.compile(rf"\b{_YEAR}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\b"),  # 20140312
    re.compile(rf"\b{_YEAR}\b"),                                          # 2014 (last)
]


def remove_dates(text: str) -> str:
    """Lowercase the text and replace years and full dates by a space.

    Used as the TF-IDF preprocessor. scikit-learn skips its own lowercasing
    when a preprocessor is given, so lowercasing is done here.
    """
    text = text.lower()
    for pattern in DATE_PATTERNS:
        text = pattern.sub(" ", text)
    return text


def make_tfidf_vectorizer() -> TfidfVectorizer:
    """TF-IDF with the settings in config.yaml (shared by all TF-IDF models)."""
    settings = dict(_config["tfidf"])
    drop_dates = settings.pop("remove_dates", False)
    settings["ngram_range"] = tuple(settings["ngram_range"])
    if drop_dates:
        settings["preprocessor"] = remove_dates
    return TfidfVectorizer(**settings)
