"""Testes de integridade estrutural e sintática dos notebooks de reprodução."""

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"


class TestNotebooksIntegrity(unittest.TestCase):
    def test_expected_notebooks_exist(self) -> None:
        expected = [
            NOTEBOOKS_DIR / "eval_distil_whisper_base.ipynb",
            NOTEBOOKS_DIR / "eval_distil_whisper_finetuned.ipynb",
        ]
        for path in expected:
            self.assertTrue(path.exists(), f"Notebook ausente: {path}")

    def test_notebooks_are_valid_json_without_widget_bloat_and_valid_python(self) -> None:
        for nb_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
            with nb_path.open("r", encoding="utf-8") as f:
                nb = json.load(f)

            self.assertNotIn(
                "widgets",
                nb.get("metadata", {}),
                f"{nb_path.name} ainda contém metadata.widgets inchado do Colab.",
            )

            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                lines = cell.get("source", [])
                py_lines = [ln for ln in lines if not ln.lstrip().startswith("!")]
                code = "".join(py_lines)
                try:
                    compile(code, f"{nb_path.name}:cell_{idx}", "exec")
                except SyntaxError as exc:
                    self.fail(f"Erro de sintaxe em {nb_path.name} célula {idx}: {exc}")

    def test_notebooks_preserve_recorded_wer_logs(self) -> None:
        expected_wers = {
            "eval_distil_whisper_base.ipynb": "33.06290518266155",
            "eval_distil_whisper_finetuned.ipynb": "24.196374955575436",
        }
        for name, expected_wer in expected_wers.items():
            nb_path = NOTEBOOKS_DIR / name
            raw = nb_path.read_text(encoding="utf-8")
            self.assertIn(
                expected_wer,
                raw,
                f"Log original de WER ({expected_wer}) não encontrado em {name}.",
            )


if __name__ == "__main__":
    unittest.main()
