import math
import unittest

import numpy as np

from src.char_language_model import CharacterVocabulary, WittenBellCharacterLM


class CharacterLanguageModelTests(unittest.TestCase):
    def test_unseen_character_and_context_are_finite(self):
        vocab = CharacterVocabulary.fit(["Aa! ", "Bb?"])
        model = WittenBellCharacterLM(5, vocab).fit([vocab.encode("Aa! "), vocab.encode("Aa?")])
        values = model.score_many([vocab.encode("Ω unseen")], (3, 5))
        self.assertTrue(np.isfinite(values[3]).all()); self.assertTrue(np.isfinite(values[5]).all())

    def test_training_text_scores_above_unrelated_text(self):
        vocab = CharacterVocabulary.fit(["aaaaa", "zzzzz"])
        model = WittenBellCharacterLM(3, vocab).fit([vocab.encode("aaaaa")] * 5)
        scores = model.score_many([vocab.encode("aaaaa"), vocab.encode("zzzzz")], (3,))[3]
        self.assertGreater(scores[0], scores[1])

    def test_only_frozen_contexts_are_allowed(self):
        vocab = CharacterVocabulary.fit(["abc"])
        with self.assertRaises(ValueError): WittenBellCharacterLM(4, vocab)


if __name__ == "__main__": unittest.main()
