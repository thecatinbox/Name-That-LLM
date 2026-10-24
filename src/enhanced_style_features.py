"""Small extension of the existing style transformer for the feature-upgrade experiment.

The existing :class:`StyleFeatures` remains unchanged and supplies counts, sentence
mean/std, word length, type-token ratio, Unicode punctuation/dashes, case/digit
ratios, and Markdown indicators.  This module adds only the requested missing
features. Sentence splitting remains approximate rather than linguistic.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.utils.validation import check_is_fitted

from .style_features import SENTENCE_BOUNDARY, StyleFeatures, WORD, _texts


RAW_ADDITION_NAMES = ("sentence_words_max",)
RATE_ADDITION_NAMES = (
    "question_mark_rate", "exclamation_mark_rate", "straight_double_quote_rate",
    "curly_double_quote_rate", "contractions_per_word", "articles_per_word",
    "pronouns_per_word", "auxiliaries_per_word", "conjunctions_per_word",
    "prepositions_per_word", "unicode_bullet_line_ratio",
)
CONTRACTION = re.compile(r"\b\w+['’](?:t|s|d|ll|re|ve|m)\b", flags=re.IGNORECASE | re.UNICODE)
FUNCTION_WORDS = {
    "articles": frozenset("a an the".split()),
    "pronouns": frozenset("i me my mine myself we us our ours ourselves you your yours yourself yourselves he him his himself she her hers herself it its itself they them their theirs themselves".split()),
    "auxiliaries": frozenset("am is are was were be been being have has had do does did can could may might must shall should will would".split()),
    "conjunctions": frozenset("and but or nor for yet so although because since unless while whereas if though".split()),
    "prepositions": frozenset("about above across after against along among around at before behind below beneath beside between beyond by despite down during except for from in inside into near of off on onto out outside over past through throughout to toward under underneath until up upon with within without".split()),
}


class EnhancedStyleFeatures(TransformerMixin, BaseEstimator):
    """Existing style features plus 12 fixed, nonnegative additions in CSR form."""

    def __init__(self, include_raw_lengths: bool = True):
        self.include_raw_lengths = include_raw_lengths

    def fit(self, X, y=None):
        texts = _texts(X)
        self.base_ = StyleFeatures(include_raw_lengths=self.include_raw_lengths).fit(texts, y)
        self.n_features_out_ = len(self.base_.get_feature_names_out()) + len(RATE_ADDITION_NAMES) + (
            len(RAW_ADDITION_NAMES) if self.include_raw_lengths else 0
        )
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_out_")
        names = list(self.base_.get_feature_names_out())
        if self.include_raw_lengths:
            names.extend(RAW_ADDITION_NAMES)
        names.extend(RATE_ADDITION_NAMES)
        return np.asarray(names, dtype=object)

    def transform(self, X):
        check_is_fitted(self, "n_features_out_")
        texts = _texts(X)
        base = self.base_.transform(texts)
        records = []
        for text in texts:
            tokens = WORD.findall(text)
            folded = [token.casefold() for token in tokens]
            n_char, n_word = len(text), len(tokens)
            char_den, word_den = max(n_char, 1), max(n_word, 1)
            lines = [line for line in text.splitlines() if line.strip()]
            line_den = max(len(lines), 1)
            sentence_lengths = [len(WORD.findall(piece)) for piece in SENTENCE_BOUNDARY.split(text)]
            sentence_lengths = [value for value in sentence_lengths if value]
            values = []
            if self.include_raw_lengths:
                values.append(float(max(sentence_lengths, default=0)))
            values.extend([
                text.count("?") / char_den,
                text.count("!") / char_den,
                text.count('"') / char_den,
                (text.count("“") + text.count("”")) / char_den,
                len(CONTRACTION.findall(text)) / word_den,
                *(sum(token in FUNCTION_WORDS[category] for token in folded) / word_den
                  for category in ("articles", "pronouns", "auxiliaries", "conjunctions", "prepositions")),
                sum(bool(re.match(r"^\s*[•‣◦]\s+", line)) for line in lines) / line_den,
            ])
            records.append(values)
        added = sparse.csr_matrix(np.asarray(records, dtype=np.float64).reshape(len(texts), -1))
        result = sparse.hstack([base, added], format="csr")
        if result.shape[1] != self.n_features_out_ or not np.isfinite(result.data).all():
            raise ValueError("Enhanced style feature output is invalid.")
        return result


def make_enhanced_style_block(include_raw_lengths: bool = True) -> Pipeline:
    return Pipeline([
        ("extract", EnhancedStyleFeatures(include_raw_lengths=include_raw_lengths)),
        ("scale", MaxAbsScaler()),
    ])
