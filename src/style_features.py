"""Optional text-only writing-style features with sparse sklearn pipelines.

Sentence segmentation is approximate: terminal punctuation followed by whitespace
or a newline starts a new segment. Abbreviations, dialogue, decimals and markup
are not linguistically parsed. Word counts use Unicode regex tokens, not LLM tokens.
"""

from __future__ import annotations

import re

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.utils.validation import check_is_fitted


WORD = re.compile(r"\b\w+(?:['’]\w+)*\b", flags=re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r"[.!?]+[\"'”’\)\]]*\s+|\n+")
RAW_LENGTH_NAMES = (
    "log1p_character_count", "log1p_word_count", "log1p_sentence_count",
    "sentence_words_mean", "sentence_words_std", "log1p_paragraph_count", "log1p_newline_count",
)
INVERSE_LENGTH_NAMES = ("sentences_per_word", "paragraphs_per_word", "newlines_per_character")
RATE_NAMES = (
    "sentences_per_word", "paragraphs_per_word", "newlines_per_character", "mean_word_characters",
    "comma_rate", "colon_rate", "semicolon_rate", "parenthesis_rate", "dash_rate", "em_dash_rate",
    "en_dash_rate", "hyphen_rate", "spaced_em_dash_rate", "quotation_rate", "ascii_apostrophe_rate",
    "curly_apostrophe_rate", "uppercase_letter_ratio", "digit_character_ratio",
    "markdown_heading_line_ratio", "markdown_list_line_ratio", "markdown_quote_line_ratio",
    "markdown_fence_line_ratio", "markdown_inline_backtick_rate", "markdown_emphasis_rate",
    "markdown_link_per_word", "type_token_ratio",
)


def _texts(X) -> list[str]:
    if isinstance(X, (str, bytes)) or getattr(X, "ndim", 1) != 1:
        raise ValueError("Supply a one-dimensional sequence of passage strings, never an ID/group table.")
    result = []
    for value in X:
        if value is None or isinstance(value, (float, np.floating)) and np.isnan(value):
            value = ""
        if not isinstance(value, str):
            raise TypeError("StyleFeatures accepts strings or missing values only.")
        result.append(value.replace("\r\n", "\n").replace("\r", "\n"))
    return result


class StyleFeatures(TransformerMixin, BaseEstimator):
    """Extract 33 nonnegative features as CSR, without learning from the corpus.

    Absolute counts use log1p. Punctuation and digit rates divide by characters;
    uppercase divides by alphabetic characters; layout counts become rates.
    Blank/no-word denominators yield zero. Type-token ratio uses casefolded tokens.

    include_raw_lengths=False drops absolute count totals, sentence-length mean/std,
    and inverse-layout count rates. With one paragraph, paragraphs/words is exactly
    inverse word count. Other relative rates and lexical diversity
    can still correlate with length: the ablation is not length-independent.
    """

    def __init__(self, include_raw_lengths: bool = True):
        self.include_raw_lengths = include_raw_lengths

    def fit(self, X, y=None):
        _texts(X)
        self.n_features_out_ = len(RATE_NAMES) + len(RAW_LENGTH_NAMES) if self.include_raw_lengths else len(RATE_NAMES) - len(INVERSE_LENGTH_NAMES)
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_out_")
        rates = RATE_NAMES if self.include_raw_lengths else tuple(name for name in RATE_NAMES if name not in INVERSE_LENGTH_NAMES)
        return np.asarray((RAW_LENGTH_NAMES if self.include_raw_lengths else ()) + rates, dtype=object)

    def transform(self, X):
        check_is_fitted(self, "n_features_out_")
        records = []
        for text in _texts(X):
            tokens = WORD.findall(text)
            n_char, n_word = len(text), len(tokens)
            char_den, word_den = max(n_char, 1), max(n_word, 1)
            lines = [line for line in text.splitlines() if line.strip()]
            line_den = max(len(lines), 1)
            lengths = [len(WORD.findall(piece)) for piece in SENTENCE_BOUNDARY.split(text)]
            lengths = [length for length in lengths if length]
            n_sentence = len(lengths)
            n_paragraph = sum(bool(piece.strip()) for piece in re.split(r"\n[ \t]*\n+", text))
            n_newline = text.count("\n")
            letters = sum(character.isalpha() for character in text)
            values = []
            if self.include_raw_lengths:
                values.extend([
                    np.log1p(n_char), np.log1p(n_word), np.log1p(n_sentence),
                    float(np.mean(lengths)) if lengths else 0.0, float(np.std(lengths)) if lengths else 0.0,
                    np.log1p(n_paragraph), np.log1p(n_newline),
                ])
            values.extend([
                n_sentence / word_den, n_paragraph / word_den, n_newline / char_den,
                sum(map(len, tokens)) / word_den,
                text.count(",") / char_den, text.count(":") / char_den, text.count(";") / char_den,
                sum(text.count(character) for character in "()") / char_den,
                sum(text.count(character) for character in "-–—") / char_den,
                text.count("—") / char_den, text.count("–") / char_den, text.count("-") / char_den,
                len(re.findall(r"\s—\s", text)) / char_den,
                sum(text.count(character) for character in "\"'“”‘’") / char_den,
                text.count("'") / char_den, text.count("’") / char_den,
                sum(character.isupper() for character in text) / max(letters, 1),
                sum(character.isdigit() for character in text) / char_den,
                sum(bool(re.match(r"^\s{0,3}#{1,6}\s", line)) for line in lines) / line_den,
                sum(bool(re.match(r"^\s*(?:[-+*]|\d+[.)])\s+", line)) for line in lines) / line_den,
                sum(bool(re.match(r"^\s*>\s?", line)) for line in lines) / line_den,
                sum(bool(re.match(r"^\s*(?:`{3,}|~{3,})", line)) for line in lines) / line_den,
                text.count("`") / char_den,
                (text.count("*") + text.count("_")) / char_den,
                len(re.findall(r"\[[^\]\n]+\]\([^\)\n]+\)", text)) / word_den,
                len({token.casefold() for token in tokens}) / word_den,
            ])
            if not self.include_raw_lengths:
                values = [value for name, value in zip(RATE_NAMES, values) if name not in INVERSE_LENGTH_NAMES]
            records.append(values)
        matrix = sparse.csr_matrix(np.asarray(records, dtype=np.float64).reshape(len(records), self.n_features_out_))
        if not np.isfinite(matrix.data).all():
            raise ValueError("Style features contain nonfinite values.")
        return matrix


def make_style_block(include_raw_lengths: bool = True) -> Pipeline:
    """MaxAbsScaler learns training-only maxima and preserves sparse matrices."""
    return Pipeline([
        ("extract", StyleFeatures(include_raw_lengths=include_raw_lengths)),
        ("scale", MaxAbsScaler()),
    ])


def build_style_pipeline(base_config: dict, *, include_tfidf: bool = True,
                         include_raw_lengths: bool = False, style_weight: float = 0.1) -> Pipeline:
    """Optional sklearn pipeline; the existing baseline factory remains unchanged."""
    from .baseline import build_pipeline

    if not np.isfinite(style_weight) or style_weight <= 0:
        raise ValueError("style_weight must be a positive finite number.")
    baseline = build_pipeline(base_config)
    blocks = [("style", make_style_block(include_raw_lengths))]
    weights = {"style": style_weight}
    if include_tfidf:
        blocks.insert(0, ("tfidf", clone(baseline.named_steps["features"])))
        weights["tfidf"] = 1.0
    return Pipeline([
        ("features", FeatureUnion(blocks, transformer_weights=weights, n_jobs=1)),
        ("classifier", clone(baseline.named_steps["classifier"])),
    ])
