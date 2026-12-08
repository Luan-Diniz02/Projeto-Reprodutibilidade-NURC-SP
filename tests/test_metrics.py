"""Testes unitários para o módulo de métricas ASR (WER, CER e decomposição S/D/I)."""

import unittest

from nurc_asr.metrics import align_tokens, compute_corpus_metrics, compute_utterance_wer
from nurc_asr.normalization import PRESET_STANDARD_PTBR, normalize_text


class TestMetrics(unittest.TestCase):
    def test_perfect_match_has_zero_wer_and_cer(self) -> None:
        metrics = compute_corpus_metrics(
            references=["bom dia são paulo"],
            predictions=["bom dia são paulo"],
        )
        self.assertEqual(metrics.wer, 0.0)
        self.assertEqual(metrics.cer, 0.0)
        self.assertEqual(metrics.hits, 4)
        self.assertEqual(metrics.substitutions, 0)
        self.assertEqual(metrics.deletions, 0)
        self.assertEqual(metrics.insertions, 0)

    def test_substitution_deletion_and_insertion_counts(self) -> None:
        # Alinhamento ótimo único (custo 3): eq(o), sub(gato->pato), eq(azul), del(preto), eq(pulou), eq(muito), ins(alto)
        counts, ops = align_tokens(
            ["o", "gato", "azul", "preto", "pulou", "muito"],
            ["o", "pato", "azul", "pulou", "muito", "alto"],
        )
        self.assertEqual(counts.hits, 4)
        self.assertEqual(counts.substitutions, 1)
        self.assertEqual(counts.deletions, 1)
        self.assertEqual(counts.insertions, 1)
        self.assertEqual(counts.total_errors, 3)
        self.assertAlmostEqual(counts.error_rate, 0.5)
        self.assertEqual(len(ops), 7)

    def test_corpus_wer_aggregates_globally_not_by_average(self) -> None:
        # Utterance 1: 1 word, 1 error (100% utter WER)
        # Utterance 2: 9 words, 0 errors (0% utter WER)
        # Global corpus WER = 1 / 10 = 10%, not mean(100%, 0%) = 50%
        refs = ["oi", "um dois três quatro cinco seis sete oito nove"]
        hyps = ["olá", "um dois três quatro cinco seis sete oito nove"]
        metrics = compute_corpus_metrics(refs, hyps)
        self.assertAlmostEqual(metrics.wer, 0.1)
        self.assertAlmostEqual(metrics.wer_percent, 10.0)
        self.assertEqual(metrics.total_ref_words, 10)
        self.assertEqual(metrics.num_utterances, 2)

    def test_normalizer_removes_spurious_case_and_punctuation_errors(self) -> None:
        refs = ["São Paulo, Brasil!"]
        hyps = ["são paulo brasil"]
        raw = compute_corpus_metrics(refs, hyps)
        norm = compute_corpus_metrics(
            refs, hyps, normalizer=lambda s: normalize_text(s, PRESET_STANDARD_PTBR)
        )
        self.assertGreater(raw.wer, 0.0)
        self.assertEqual(norm.wer, 0.0)

    def test_edge_case_empty_reference_and_empty_prediction(self) -> None:
        counts = compute_utterance_wer("", "")
        self.assertEqual(counts.error_rate, 0.0)
        self.assertEqual(counts.total_errors, 0)

    def test_edge_case_empty_reference_nonempty_prediction(self) -> None:
        counts = compute_utterance_wer("", "ruído")
        self.assertEqual(counts.insertions, 1)
        self.assertEqual(counts.error_rate, 1.0)

    def test_mismatched_lengths_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_corpus_metrics(["a", "b"], ["a"])

    def test_empty_lists_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_corpus_metrics([], [])


if __name__ == "__main__":
    unittest.main()
