"""Interface de linha de comando (CLI) do projeto NURC-SP ASR Reproducibility."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from nurc_asr.benchmark import format_benchmark_report, load_benchmark_data
from nurc_asr.error_analysis import (
    analyze_predictions,
    format_error_analysis,
    load_predictions_jsonl,
)
from nurc_asr.evaluate import DEFAULT_DATASET, EvaluationConfig, resolve_model_id, run_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nurc-asr",
        description="Auditoria de reprodutibilidade, avaliação em batch e análise de erros ASR (NURC-SP).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcomando: report
    p_report = subparsers.add_parser(
        "report",
        help="Exibe o relatório comparativo auditado (Artigo vs. Reprodução) e scorecard.",
    )
    p_report.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Caminho para benchmark_results.json (padrão: results/benchmark_results.json).",
    )
    p_report.add_argument(
        "--json",
        action="store_true",
        help="Imprime os dados do benchmark em formato JSON.",
    )

    # Subcomando: analyze
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Analisa predições JSONL: WER/CER em 3 perfis de normalização e decomposição S/D/I.",
    )
    p_analyze.add_argument(
        "input_jsonl",
        type=Path,
        help="Arquivo JSONL com campos 'reference' e 'prediction'.",
    )
    p_analyze.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Quantidade de confusões e piores enunciados a listar (padrão: 5).",
    )
    p_analyze.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Salva o relatório completo da análise em JSON.",
    )

    # Subcomando: evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Executa (ou valida com --dry-run) inferência ASR em batch no split de teste.",
    )
    p_eval.add_argument(
        "--model",
        required=True,
        help="Atalho ('base' ou 'finetuned') ou repositório Hugging Face completo.",
    )
    p_eval.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Dataset Hugging Face (padrão: {DEFAULT_DATASET}).",
    )
    p_eval.add_argument("--split", default="test", help="Split de avaliação (padrão: test).")
    p_eval.add_argument("--batch-size", type=int, default=8, help="Tamanho do batch (padrão: 8).")
    p_eval.add_argument("--seed", type=int, default=42, help="Semente aleatória (padrão: 42).")
    p_eval.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limita o número de amostras (útil para smoke tests).",
    )
    p_eval.add_argument(
        "--no-fp16",
        action="store_true",
        help="Desativa inferência em float16 na GPU.",
    )
    p_eval.add_argument(
        "--output-dir",
        default="outputs/eval_run",
        help="Diretório de saída para predictions.jsonl e summary.json.",
    )
    p_eval.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida parâmetros e imprime o plano sem baixar modelo nem usar GPU.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "report":
            data = load_benchmark_data(args.benchmark)
            if args.json:
                print(json.dumps(data, indent=2, ensure_ascii=False))
            else:
                print(format_benchmark_report(data))
            return 0

        if args.command == "analyze":
            records = load_predictions_jsonl(args.input_jsonl)
            report = analyze_predictions(records, top_k=args.top_k)
            print(format_error_analysis(report))
            if args.output_json is not None:
                args.output_json.parent.mkdir(parents=True, exist_ok=True)
                args.output_json.write_text(
                    json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(f"\nRelatório salvo em: {args.output_json}")
            return 0

        if args.command == "evaluate":
            cfg = EvaluationConfig(
                model_id=resolve_model_id(args.model),
                dataset_id=args.dataset,
                split=args.split,
                batch_size=args.batch_size,
                fp16=not args.no_fp16,
                seed=args.seed,
                max_samples=args.max_samples,
                output_dir=args.output_dir,
                dry_run=args.dry_run,
            )
            result = run_evaluation(cfg)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
