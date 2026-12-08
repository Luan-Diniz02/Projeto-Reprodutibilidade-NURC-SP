"""Análise de erros ASR e sensibilidade à normalização textual em Português Brasileiro."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nurc_asr.metrics import CorpusMetrics, align_tokens, compute_corpus_metrics
from nurc_asr.normalization import (
    NormalizationConfig,
    PRESET_RAW,
    PRESET_SPONTANEOUS_PTBR,
    PRESET_STANDARD_PTBR,
    normalize_text,
)


@dataclass(frozen=True)
class UtteranceRecord:
    """Registro individual de referência e transcrição ASR."""

    id: str
    reference: str
    prediction: str


@dataclass(frozen=True)
class ErrorAnalysisReport:
    """Relatório estruturado de análise de erros e sensibilidade à normalização."""

    num_utterances: int
    metrics_by_profile: dict[str, CorpusMetrics]
    top_substitutions: list[tuple[str, str, int]]
    top_deletions: list[tuple[str, int]]
    top_insertions: list[tuple[str, int]]
    worst_utterances: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_utterances": self.num_utterances,
            "metrics_by_profile": {
                k: v.to_dict() for k, v in self.metrics_by_profile.items()
            },
            "top_substitutions": [
                {"reference": r, "prediction": h, "count": c}
                for r, h, c in self.top_substitutions
            ],
            "top_deletions": [
                {"token": tok, "count": c} for tok, c in self.top_deletions
            ],
            "top_insertions": [
                {"token": tok, "count": c} for tok, c in self.top_insertions
            ],
            "worst_utterances": self.worst_utterances,
        }


def load_predictions_jsonl(path: Path | str) -> list[UtteranceRecord]:
    """Carrega predições no formato JSONL com chaves 'reference' e 'prediction'."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Arquivo JSONL não encontrado: {target}")

    records: list[UtteranceRecord] = []
    with target.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON inválido na linha {line_no} de {target}: {exc}") from exc

            if "reference" not in obj or "prediction" not in obj:
                raise ValueError(
                    f"Linha {line_no} de {target} deve conter as chaves 'reference' e 'prediction'."
                )
            records.append(
                UtteranceRecord(
                    id=str(obj.get("id", f"utt_{line_no:04d}")),
                    reference=str(obj["reference"]),
                    prediction=str(obj["prediction"]),
                )
            )

    if not records:
        raise ValueError(f"Nenhum registro válido encontrado em {target}.")
    return records


def analyze_predictions(
    records: list[UtteranceRecord],
    top_k: int = 5,
    error_profile: NormalizationConfig = PRESET_STANDARD_PTBR,
) -> ErrorAnalysisReport:
    """Executa análise comparativa de perfis de normalização e decomposição de erros."""
    if not records:
        raise ValueError("A lista de registros para análise não pode estar vazia.")
    if top_k < 1:
        raise ValueError("top_k deve ser >= 1.")

    references = [r.reference for r in records]
    predictions = [r.prediction for r in records]

    profiles: dict[str, NormalizationConfig] = {
        "raw": PRESET_RAW,
        "standard_ptbr": PRESET_STANDARD_PTBR,
        "spontaneous_ptbr": PRESET_SPONTANEOUS_PTBR,
    }

    metrics_by_profile: dict[str, CorpusMetrics] = {}
    for name, cfg in profiles.items():
        metrics_by_profile[name] = compute_corpus_metrics(
            references,
            predictions,
            normalizer=lambda s, c=cfg: normalize_text(s, c),
        )

    sub_counter: Counter[tuple[str, str]] = Counter()
    del_counter: Counter[str] = Counter()
    ins_counter: Counter[str] = Counter()
    utterance_scores: list[dict[str, Any]] = []

    for rec in records:
        ref_norm = normalize_text(rec.reference, error_profile)
        hyp_norm = normalize_text(rec.prediction, error_profile)
        counts, ops = align_tokens(ref_norm.split(), hyp_norm.split())
        for op, r_tok, h_tok in ops:
            if op == "sub":
                sub_counter[(r_tok, h_tok)] += 1
            elif op == "del":
                del_counter[r_tok] += 1
            elif op == "ins":
                ins_counter[h_tok] += 1

        utterance_scores.append(
            {
                "id": rec.id,
                "wer_percent": round(counts.error_rate * 100.0, 2),
                "substitutions": counts.substitutions,
                "deletions": counts.deletions,
                "insertions": counts.insertions,
                "reference": rec.reference,
                "prediction": rec.prediction,
            }
        )

    utterance_scores.sort(key=lambda item: (-item["wer_percent"], item["id"]))

    return ErrorAnalysisReport(
        num_utterances=len(records),
        metrics_by_profile=metrics_by_profile,
        top_substitutions=[(r, h, c) for (r, h), c in sub_counter.most_common(top_k)],
        top_deletions=del_counter.most_common(top_k),
        top_insertions=ins_counter.most_common(top_k),
        worst_utterances=utterance_scores[:top_k],
    )


def format_error_analysis(report: ErrorAnalysisReport) -> str:
    """Formata o relatório de análise de erros para saída limpa no terminal."""
    lines: list[str] = []
    lines.append("=" * 86)
    lines.append(
        f"  ANÁLISE DE ERROS ASR & SENSIBILIDADE À NORMALIZAÇÃO ({report.num_utterances} enunciados)"
    )
    lines.append("=" * 86)
    lines.append(f"  {'Perfil':<20} {'WER':>8} {'CER':>8} {'Hits':>7} {'Sub':>6} {'Del':>6} {'Ins':>6}")
    lines.append("  " + "-" * 68)
    for profile, m in report.metrics_by_profile.items():
        lines.append(
            f"  {profile:<20} {m.wer_percent:>7.2f}% {m.cer_percent:>7.2f}% "
            f"{m.hits:>7} {m.substitutions:>6} {m.deletions:>6} {m.insertions:>6}"
        )

    raw_wer = report.metrics_by_profile["raw"].wer_percent
    spont_wer = report.metrics_by_profile["spontaneous_ptbr"].wer_percent
    lines.append("")
    lines.append(
        f"  Sensibilidade (raw -> spontaneous_ptbr): {raw_wer:.2f}% -> {spont_wer:.2f}% "
        f"({spont_wer - raw_wer:+.2f} p.p.)"
    )

    if report.top_substitutions:
        lines.append("")
        lines.append("  Top Substituições (ref -> pred):")
        for ref_tok, hyp_tok, count in report.top_substitutions:
            lines.append(f"    - '{ref_tok}' -> '{hyp_tok}' ({count}x)")

    if report.top_deletions:
        lines.append("  Top Deleções:")
        lines.append(
            "    - " + ", ".join(f"'{tok}' ({c}x)" for tok, c in report.top_deletions)
        )

    if report.top_insertions:
        lines.append("  Top Inserções:")
        lines.append(
            "    - " + ", ".join(f"'{tok}' ({c}x)" for tok, c in report.top_insertions)
        )

    lines.append("=" * 86)
    return "\n".join(lines)
