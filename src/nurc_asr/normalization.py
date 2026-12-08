"""Normalização de texto para avaliação ASR em Português Brasileiro (fala espontânea NURC-SP)."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Marcadores de hesitação e preenchimento comuns em transcrições de fala espontânea (NURC-SP)
DEFAULT_PTBR_FILLERS: frozenset[str] = frozenset(
    {
        "eh",
        "éh",
        "ah",
        "ãh",
        "uh",
        "hm",
        "hmm",
        "hum",
        "éé",
        "aa",
    }
)

# Marcações típicas de transcrição do corpus NURC-SP: ((incompreensível)), /, ::, ...
_NURC_ANNOTATION_RE = re.compile(r"\(\([^)]*\)\)|::|\.\.\.|/")
_PUNCTUATION_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NormalizationConfig:
    """Configuração explícita e auditável de normalização textual."""

    lowercase: bool = True
    strip_nurc_annotations: bool = False
    strip_punctuation: bool = True
    remove_accents: bool = False
    remove_fillers: bool = False
    collapse_whitespace: bool = True
    fillers: frozenset[str] = DEFAULT_PTBR_FILLERS


PRESET_RAW = NormalizationConfig(
    lowercase=False,
    strip_nurc_annotations=False,
    strip_punctuation=False,
    remove_accents=False,
    remove_fillers=False,
    collapse_whitespace=True,
)

PRESET_STANDARD_PTBR = NormalizationConfig(
    lowercase=True,
    strip_nurc_annotations=False,
    strip_punctuation=True,
    remove_accents=False,
    remove_fillers=False,
    collapse_whitespace=True,
)

PRESET_SPONTANEOUS_PTBR = NormalizationConfig(
    lowercase=True,
    strip_nurc_annotations=True,
    strip_punctuation=True,
    remove_accents=False,
    remove_fillers=True,
    collapse_whitespace=True,
)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_text(text: str, config: NormalizationConfig | None = None) -> str:
    """Normaliza uma transcrição de acordo com a configuração informada.

    Args:
        text: Texto bruto de referência ou predição ASR.
        config: Instância de NormalizationConfig. Se None, usa PRESET_STANDARD_PTBR.

    Returns:
        Texto normalizado pronto para tokenização e cálculo de WER/CER.
    """
    if not isinstance(text, str):
        raise TypeError(f"Esperado str para normalização, recebido {type(text).__name__}.")

    cfg = config if config is not None else PRESET_STANDARD_PTBR
    result = unicodedata.normalize("NFC", text)

    if cfg.strip_nurc_annotations:
        result = _NURC_ANNOTATION_RE.sub(" ", result)

    if cfg.lowercase:
        result = result.lower()

    if cfg.strip_punctuation:
        result = _PUNCTUATION_RE.sub(" ", result)

    if cfg.remove_accents:
        result = _strip_accents(result)

    if cfg.collapse_whitespace:
        result = _WHITESPACE_RE.sub(" ", result).strip()

    if cfg.remove_fillers and result:
        filler_set = cfg.fillers
        if cfg.remove_accents:
            filler_set = frozenset(_strip_accents(f.lower()) for f in filler_set)
        elif cfg.lowercase:
            filler_set = frozenset(f.lower() for f in filler_set)
        tokens = [tok for tok in result.split() if tok not in filler_set]
        result = " ".join(tokens)

    return result
