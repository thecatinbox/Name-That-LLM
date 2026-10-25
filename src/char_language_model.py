"""Class-specific interpolated character language-model attribution."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np


BOS = -1


@dataclass
class CharacterVocabulary:
    """Training-only character map with explicit unknown and end symbols."""

    character_to_id: dict[str, int]

    @classmethod
    def fit(cls, texts) -> "CharacterVocabulary":
        return cls({character: index for index, character in enumerate(sorted(set().union(*(set(text) for text in texts))))})

    @property
    def unknown_id(self) -> int: return len(self.character_to_id)

    @property
    def end_id(self) -> int: return len(self.character_to_id) + 1

    @property
    def predicted_vocabulary_size(self) -> int: return len(self.character_to_id) + 2

    def encode(self, text: str) -> list[int]:
        unknown = self.unknown_id
        return [self.character_to_id.get(character, unknown) for character in text]


class WittenBellCharacterLM:
    """Recursive interpolated Witten-Bell LM with an add-alpha unigram base.

    For a seen context h, lambda(h)=N(h)/(N(h)+T(h)), where N is its
    total continuation count and T its number of distinct continuations.
    P(c|h)=lambda*MLE(c|h)+(1-lambda)*P(c|suffix(h)). An unseen context
    backs off completely. Additive unigram smoothing gives finite mass to
    explicit UNK and EOS symbols. Counts and Witten-Bell weights are learned
    from the supplied training passages only.
    """

    def __init__(self, maximum_context: int, vocabulary: CharacterVocabulary,
                 unigram_alpha: float = 0.5, boundary_prefix_length: int = 5):
        if maximum_context not in (3, 5): raise ValueError("Only frozen contexts 3 and 5 are allowed.")
        if boundary_prefix_length != 5 or unigram_alpha != 0.5: raise ValueError("Frozen smoothing or boundary handling changed.")
        self.maximum_context = maximum_context; self.vocabulary = vocabulary
        self.unigram_alpha = unigram_alpha; self.boundary_prefix_length = boundary_prefix_length

    def fit(self, encoded_texts) -> "WittenBellCharacterLM":
        size = self.vocabulary.predicted_vocabulary_size
        self.unigrams_ = np.zeros(size, dtype=np.int64); self.events_ = [None] + [defaultdict(int) for _ in range(self.maximum_context)]
        for encoded in encoded_texts:
            sequence = [BOS] * self.boundary_prefix_length + list(encoded) + [self.vocabulary.end_id]
            for position in range(self.boundary_prefix_length, len(sequence)):
                symbol = sequence[position]; self.unigrams_[symbol] += 1
                for order in range(1, self.maximum_context + 1):
                    context = tuple(sequence[position - order:position]); self.events_[order][(context, symbol)] += 1
        self.context_totals_, self.context_types_ = [None], [None]
        for order in range(1, self.maximum_context + 1):
            totals, types = defaultdict(int), defaultdict(int)
            for (context, _), count in self.events_[order].items(): totals[context] += count; types[context] += 1
            self.context_totals_.append(dict(totals)); self.context_types_.append(dict(types))
            self.events_[order] = dict(self.events_[order])
        denominator = int(self.unigrams_.sum()) + self.unigram_alpha * size
        self.unigram_probabilities_ = (self.unigrams_ + self.unigram_alpha) / denominator
        return self

    def score_many(self, encoded_texts, depths=(3, 5)) -> dict[int, np.ndarray]:
        depths = tuple(sorted(set(depths)))
        if not depths or max(depths) > self.maximum_context or any(depth not in (3, 5) for depth in depths):
            raise ValueError("Requested depth is outside the frozen fitted model.")
        output = {depth: np.empty(len(encoded_texts), dtype=np.float64) for depth in depths}
        for row, encoded in enumerate(encoded_texts):
            sequence = [BOS] * self.boundary_prefix_length + list(encoded) + [self.vocabulary.end_id]
            totals = {depth: 0.0 for depth in depths}
            for position in range(self.boundary_prefix_length, len(sequence)):
                symbol = sequence[position]; probability = float(self.unigram_probabilities_[symbol])
                for order in range(1, max(depths) + 1):
                    context = tuple(sequence[position - order:position]); count_total = self.context_totals_[order].get(context, 0)
                    if count_total:
                        weight = count_total / (count_total + self.context_types_[order][context])
                        event_count = self.events_[order].get((context, symbol), 0)
                        probability = weight * (event_count / count_total) + (1.0 - weight) * probability
                    if order in totals: totals[order] += math.log(probability)
            denominator = len(encoded) + 1
            for depth in depths: output[depth][row] = totals[depth] / denominator
        return output
