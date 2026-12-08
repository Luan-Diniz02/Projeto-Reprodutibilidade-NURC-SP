"""Testes para benchmark auditável, análise de erros, runner dry-run e CLI."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from nurc_asr.benchmark import (
    compute_finetuning_gain,
    format_benchmark_report,
    load_benchmark_data,
    parse_model_benchmarks,
)
from nurc_asr.cli import main as cli_main
from nurc_asr.error_analysis import analyze_predictions, load_predictions_jsonl
from nurc_asr.evaluate import EvaluationConfig, resolve_model_id, run_evaluation

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_JSONL = REPO_ROOT / "examples" / "sample_predictions.jsonl"


class TestBenchmarkAndErrorAnalysis(unittest.TestCase):
    def test_benchmark_json_values_and_finetuning_gain(self) -> None:
        data = load_benchmark_data()
        models = parse_model_benchmarks(data)
        self.assertEqual(len(models), 4)

        by_id = {m.id: m for m in models}
        self.assertIsNone(by_id["wav2vec2-nurc-sp-1"].reproduced_wer)
        self.assertIsNone(by_id["wav2vec2-nurc-sp-2"].reproduced_wer)
        self.assertAlmostEqual(by_id["distil-whisper-base"].reproduced_wer or 0.0, 33.06290518266155)
        self.assertAlmostEqual(by_id["distil-whisper-finetuned"].reproduced_wer or 0.0, 24.196374955575436)
        self.assertAlmostEqual(by_id["distil-whisper-base"].delta_pp or 0.0, -3.1870948, places=4)
        self.assertAlmostEqual(by_id["distil-whisper-finetuned"].delta_pp or 0.0, -0.023625, places=4)

        gain = compute_finetuning_gain(models)
        self.assertAlmostEqual(gain.paper_abs_gain_pp, 12.03, places=2)
        self.assertAlmostEqual(gain.repro_abs_gain_pp, 8.86653, places=4)
        self.assertGreater(gain.repro_rel_gain_percent, 26.0)

        text = format_benchmark_report(data)
        self.assertIn("33.063%", text)
        self.assertIn("24.196%", text)

    def test_error_analysis_shows_normalization_sensitivity(self) -> None:
        records = load_predictions_jsonl(SAMPLE_JSONL)
        report = analyze_predictions(records, top_k=3)
        self.assertEqual(report.num_utterances, 6)

        raw_wer = report.metrics_by_profile["raw"].wer
        std_wer = report.metrics_by_profile["standard_ptbr"].wer
        spont_wer = report.metrics_by_profile["spontaneous_ptbr"].wer

        self.assertGreater(raw_wer, std_wer)
        self.assertGreater(std_wer, spont_wer)
        self.assertTrue(len(report.top_substitutions) >= 1)

    def test_load_predictions_invalid_jsonl_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "bad.jsonl"
            bad_file.write_text('{"id": "1", "reference": "oi"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_predictions_jsonl(bad_file)

    def test_evaluate_dry_run_and_validation(self) -> None:
        self.assertEqual(
            resolve_model_id("finetuned"),
            "RodrigoLimaRFL/distil-whisper-nurc-sp-fine-tuned",
        )
        self.assertEqual(
            resolve_model_id("base"),
            "RodrigoLimaRFL/distil-large-nurc-sp",
        )

        cfg = EvaluationConfig(model_id=resolve_model_id("finetuned"), batch_size=16, dry_run=True)
        res = run_evaluation(cfg)
        self.assertEqual(res["mode"], "dry_run")
        self.assertEqual(res["status"], "validated")

        with self.assertRaises(ValueError):
            run_evaluation(EvaluationConfig(model_id="x", batch_size=0, dry_run=True))

    def test_cli_subcommands(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["report"])
        self.assertEqual(rc, 0)
        self.assertIn("AUDITORIA DE REPRODUTIBILIDADE ASR", buf.getvalue())

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["analyze", str(SAMPLE_JSONL)])
        self.assertEqual(rc, 0)
        self.assertIn("Sensibilidade (raw -> spontaneous_ptbr)", buf.getvalue())

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["evaluate", "--model", "finetuned", "--batch-size", "16", "--dry-run"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["mode"], "dry_run")

        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli_main(["analyze", "arquivo_inexistente.jsonl"])
        self.assertEqual(rc, 1)
        self.assertIn("Erro:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
