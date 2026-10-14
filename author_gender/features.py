"""Simple, interpretable writing-style feature extraction."""
import re
import string
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


_WORD_RE = re.compile(r"\b[\w']+\b", flags=re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?]+")
_FUNCTION_WORDS = (
    "a", "an", "the", "and", "but", "or", "if", "because", "as",
    "of", "at", "by", "for", "from", "in", "into", "on", "to",
    "with", "without", "is", "am", "are", "was", "were", "be",
    "been", "being", "i", "you", "he", "she", "it", "we", "they",
    "my", "your", "his", "her", "our", "their", "this", "that",
)


def extract_style_features(text):
    """Convert one text sample into a dictionary of numeric style features."""
    text = "" if text is None else str(text)
    words = _WORD_RE.findall(text)
    sentences = [s for s in _SENTENCE_RE.split(text) if s.strip()]
    lowered_words = [w.lower() for w in words]
    word_count = len(words)
    char_count = len(text)
    sentence_count = len(sentences)

    features = {
        "char_count": float(char_count),
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "avg_sentence_length_words": float(word_count / sentence_count) if sentence_count else 0.0,
        "uppercase_ratio": float(sum(c.isupper() for c in text) / char_count) if char_count else 0.0,
        "digit_ratio": float(sum(c.isdigit() for c in text) / char_count) if char_count else 0.0,
        "whitespace_ratio": float(sum(c.isspace() for c in text) / char_count) if char_count else 0.0,
    }

    for mark in string.punctuation:
        safe_name = mark if mark.isalnum() else f"ord_{ord(mark)}"
        features[f"punct_{safe_name}_ratio"] = (
            float(text.count(mark) / char_count) if char_count else 0.0
        )

    counts = Counter(lowered_words)
    for word in _FUNCTION_WORDS:
        features[f"function_word_{word}"] = (
            float(counts[word] / word_count) if word_count else 0.0
        )

    return features


class StyleFeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer for a one-dimensional collection of text."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [extract_style_features(text) for text in X]
