"""Pacote nurc_asr: avaliação reprodutível, métricas e análise de erros ASR para o corpus NURC-SP."""

from nurc_asr.metrics import (
    AlignmentCounts,
    CorpusMetrics,
    align_tokens,
    compute_corpus_metrics,
    compute_utterance_wer,
)
from nurc_asr.normalization import (
    NormalizationConfig,
    PRESET_RAW,
    PRESET_SPONTANEOUS_PTBR,
    PRESET_STANDARD_PTBR,
    normalize_text,
)

__all__ = [
    "AlignmentCounts",
    "CorpusMetrics",
    "NormalizationConfig",
    "PRESET_RAW",
    "PRESET_SPONTANEOUS_PTBR",
    "PRESET_STANDARD_PTBR",
    "align_tokens",
    "compute_corpus_metrics",
    "compute_utterance_wer",
    "normalize_text",
]

__version__ = "1.0.0"
