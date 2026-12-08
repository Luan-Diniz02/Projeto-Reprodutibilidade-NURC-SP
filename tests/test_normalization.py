"""Testes unitários para o módulo de normalização PT-BR (fala espontânea NURC-SP)."""

import unittest

from nurc_asr.normalization import (
    NormalizationConfig,
    PRESET_RAW,
    PRESET_SPONTANEOUS_PTBR,
    PRESET_STANDARD_PTBR,
    normalize_text,
)


class TestNormalization(unittest.TestCase):
    def test_preset_raw_preserves_case_and_punctuation(self) -> None:
        text = "  São Paulo,   SP!  "
        self.assertEqual(normalize_text(text, PRESET_RAW), "São Paulo, SP!")

    def test_preset_standard_ptbr_lowercases_and_strips_punctuation(self) -> None:
        text = "Olá, São Paulo! Tudo bem?"
        self.assertEqual(
            normalize_text(text, PRESET_STANDARD_PTBR),
            "olá são paulo tudo bem",
        )

    def test_preset_spontaneous_ptbr_removes_nurc_annotations_and_fillers(self) -> None:
        text = "Então, éh... ((riso)) eu fui / ah:: lá no centro, hm."
        self.assertEqual(
            normalize_text(text, PRESET_SPONTANEOUS_PTBR),
            "então eu fui lá no centro",
        )

    def test_remove_accents_option(self) -> None:
        cfg = NormalizationConfig(
            lowercase=True,
            strip_punctuation=True,
            remove_accents=True,
            remove_fillers=True,
        )
        self.assertEqual(
            normalize_text("Éh, ação e coração em São Paulo!", cfg),
            "acao e coracao em sao paulo",
        )

    def test_empty_and_whitespace_strings(self) -> None:
        self.assertEqual(normalize_text("", PRESET_STANDARD_PTBR), "")
        self.assertEqual(normalize_text("   \t\n  ", PRESET_STANDARD_PTBR), "")

    def test_invalid_input_type_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            normalize_text(12345)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
