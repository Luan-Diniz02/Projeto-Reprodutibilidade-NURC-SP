"""Carregamento, validação e síntese do registro auditável de reprodutibilidade NURC-SP."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parents[2] / "results" / "benchmark_results.json"


@dataclass(frozen=True)
class ModelBenchmark:
    """Resultado comparativo entre o artigo original e a reprodução."""

    id: str
    name: str
    family: str
    hf_repo: str
    paper_wer: float
    reproduced_wer: float | None
    status: str
    artifact_available: bool
    notebook: str | None
    notes: str

    @property
    def delta_pp(self) -> float | None:
        """Diferença em pontos percentuais (reproduzido - artigo)."""
        if self.reproduced_wer is None:
            return None
        return self.reproduced_wer - self.paper_wer

    @property
    def relative_diff_percent(self) -> float | None:
        """Diferença relativa percentual em relação ao WER reportado no artigo."""
        if self.reproduced_wer is None or self.paper_wer == 0:
            return None
        return ((self.reproduced_wer - self.paper_wer) / self.paper_wer) * 100.0


@dataclass(frozen=True)
class FineTuningGain:
    """Impacto do fine-tuning (Base -> Fine-Tuned) no artigo e na reprodução."""

    paper_base_wer: float
    paper_ft_wer: float
    paper_abs_gain_pp: float
    paper_rel_gain_percent: float
    repro_base_wer: float
    repro_ft_wer: float
    repro_abs_gain_pp: float
    repro_rel_gain_percent: float


def load_benchmark_data(path: Path | str | None = None) -> dict[str, Any]:
    """Carrega e valida o JSON estruturado de benchmark."""
    target = Path(path) if path is not None else DEFAULT_BENCHMARK_PATH
    if not target.exists():
        raise FileNotFoundError(f"Arquivo de benchmark não encontrado: {target}")

    with target.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    required_keys = {"study", "environment", "models", "reproducibility_scorecard"}
    missing = required_keys - set(data.keys())
    if missing:
        raise ValueError(f"Chaves obrigatórias ausentes no benchmark: {sorted(missing)}")

    return data


def parse_model_benchmarks(data: dict[str, Any]) -> list[ModelBenchmark]:
    """Converte a lista de modelos do JSON em objetos ModelBenchmark validados."""
    models: list[ModelBenchmark] = []
    for item in data["models"]:
        models.append(
            ModelBenchmark(
                id=str(item["id"]),
                name=str(item["name"]),
                family=str(item["family"]),
                hf_repo=str(item["hf_repo"]),
                paper_wer=float(item["paper_wer"]),
                reproduced_wer=(
                    float(item["reproduced_wer"])
                    if item["reproduced_wer"] is not None
                    else None
                ),
                status=str(item["status"]),
                artifact_available=bool(item["artifact_available"]),
                notebook=item.get("notebook"),
                notes=str(item.get("notes", "")),
            )
        )
    return models


def compute_finetuning_gain(models: list[ModelBenchmark]) -> FineTuningGain:
    """Calcula ganho absoluto (p.p.) e relativo (%) do fine-tuning no Distil-Whisper."""
    by_id = {m.id: m for m in models}
    base = by_id.get("distil-whisper-base")
    ft = by_id.get("distil-whisper-finetuned")
    if base is None or ft is None:
        raise ValueError("Modelos 'distil-whisper-base' e 'distil-whisper-finetuned' são obrigatórios.")
    if base.reproduced_wer is None or ft.reproduced_wer is None:
        raise ValueError("Ambos os modelos Distil-Whisper precisam de WER reproduzido para calcular o ganho.")

    paper_abs = base.paper_wer - ft.paper_wer
    paper_rel = (paper_abs / base.paper_wer) * 100.0
    repro_abs = base.reproduced_wer - ft.reproduced_wer
    repro_rel = (repro_abs / base.reproduced_wer) * 100.0

    return FineTuningGain(
        paper_base_wer=base.paper_wer,
        paper_ft_wer=ft.paper_wer,
        paper_abs_gain_pp=paper_abs,
        paper_rel_gain_percent=paper_rel,
        repro_base_wer=base.reproduced_wer,
        repro_ft_wer=ft.reproduced_wer,
        repro_abs_gain_pp=repro_abs,
        repro_rel_gain_percent=repro_rel,
    )


def format_benchmark_report(data: dict[str, Any]) -> str:
    """Formata um relatório legível em texto para exibição no terminal."""
    models = parse_model_benchmarks(data)
    gain = compute_finetuning_gain(models)
    env = data["environment"]
    scorecard = data["reproducibility_scorecard"]
    avg_score = sum(item["score"] for item in scorecard) / len(scorecard)

    lines: list[str] = []
    lines.append("=" * 86)
    lines.append("  AUDITORIA DE REPRODUTIBILIDADE ASR — NURC-SP (Lima et al., 2024)")
    lines.append("=" * 86)
    lines.append(
        f"  Dataset : {data['study']['dataset_hf']} (split={data['study']['dataset_split']})"
    )
    lines.append(
        f"  Hardware: {env['original_hardware']} (artigo)  ->  {env['reproduction_hardware']} (reprodução)"
    )
    lines.append("")
    lines.append(f"  {'Modelo':<38} {'Artigo':>9} {'Reprod.':>10} {'Delta (p.p.)':>13}  {'Status'}")
    lines.append("  " + "-" * 82)

    status_labels = {
        "validated": "VALIDADO",
        "discrepancy": "DISCREPÂNCIA",
        "unavailable": "INDISPONÍVEL",
    }
    for m in models:
        paper_str = f"{m.paper_wer:.2f}%"
        repro_str = f"{m.reproduced_wer:.3f}%" if m.reproduced_wer is not None else "—"
        delta_str = f"{m.delta_pp:+.3f}" if m.delta_pp is not None else "—"
        st = status_labels.get(m.status, m.status.upper())
        lines.append(f"  {m.name:<38} {paper_str:>9} {repro_str:>10} {delta_str:>13}  {st}")

    lines.append("")
    lines.append("  IMPACTO DO FINE-TUNING (Distil-Whisper Base -> Fine-Tuned)")
    lines.append("  " + "-" * 82)
    lines.append(
        f"  Artigo     : {gain.paper_base_wer:.2f}% -> {gain.paper_ft_wer:.2f}%  "
        f"(redução de {gain.paper_abs_gain_pp:.2f} p.p. | -{gain.paper_rel_gain_percent:.2f}% relativo)"
    )
    lines.append(
        f"  Reprodução : {gain.repro_base_wer:.3f}% -> {gain.repro_ft_wer:.3f}%  "
        f"(redução de {gain.repro_abs_gain_pp:.3f} p.p. | -{gain.repro_rel_gain_percent:.2f}% relativo)"
    )
    lines.append("")
    lines.append(f"  SCORECARD DE REPRODUTIBILIDADE (Média: {avg_score:.1f}/100)")
    lines.append("  " + "-" * 82)
    for item in scorecard:
        bar_filled = int(round(item["score"] / 5))
        bar = "#" * bar_filled + "." * (20 - bar_filled)
        lines.append(
            f"  {item['dimension']:<34} [{bar}] {item['score']:>3}/100  ({item['status']})"
        )
    lines.append("=" * 86)
    return "\n".join(lines)
