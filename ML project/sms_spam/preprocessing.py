"""Text normalization and tokenization for the SMS classification pipeline."""

import re
import unicodedata
from typing import List

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z]+")
_STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)
_STEMMER = PorterStemmer()


def normalize_text(text: str) -> str:
    """Normalize SMS text while retaining URL and email placeholders."""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = _URL_RE.sub(" urltoken ", normalized)
    normalized = _EMAIL_RE.sub(" emailtoken ", normalized)
    return re.sub(r"[^a-z\s]", " ", normalized)


def tokenize_and_stem(text: str) -> List[str]:
    """Remove stopwords and stem alphabetic tokens for TF-IDF."""
    tokens = _TOKEN_RE.findall(normalize_text(text))
    return [_STEMMER.stem(token) for token in tokens if token not in _STOP_WORDS]
