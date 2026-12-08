"""Runner reprodutível de inferência e avaliação ASR em batch para modelos Whisper/Distil-Whisper."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from nurc_asr.metrics import compute_corpus_metrics
from nurc_asr.normalization import PRESET_STANDARD_PTBR, normalize_text

KNOWN_MODELS: dict[str, str] = {
    "base": "RodrigoLimaRFL/distil-large-nurc-sp",
    "finetuned": "RodrigoLimaRFL/distil-whisper-nurc-sp-fine-tuned",
}

DEFAULT_DATASET = "RodrigoLimaRFL/nurc-sp-hugging-face"


@dataclass(frozen=True)
class EvaluationConfig:
    """Parâmetros explícitos e serializáveis para reprodução determinística da avaliação."""

    model_id: str
    dataset_id: str = DEFAULT_DATASET
    split: str = "test"
    language: str = "portuguese"
    task: str = "transcribe"
    sampling_rate: int = 16000
    batch_size: int = 8
    fp16: bool = True
    seed: int = 42
    max_samples: int | None = None
    output_dir: str = "outputs/eval_run"
    dry_run: bool = False

    def validate(self) -> None:
        if not self.model_id or not self.model_id.strip():
            raise ValueError("model_id não pode ser vazio.")
        if self.batch_size < 1:
            raise ValueError("batch_size deve ser >= 1.")
        if self.sampling_rate <= 0:
            raise ValueError("sampling_rate deve ser > 0.")
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError("max_samples deve ser >= 1 quando informado.")


def resolve_model_id(model_arg: str) -> str:
    """Resolve atalhos ('base', 'finetuned') ou retorna o identificador Hugging Face direto."""
    return KNOWN_MODELS.get(model_arg.strip().lower(), model_arg.strip())


def run_evaluation(config: EvaluationConfig) -> dict[str, Any]:
    """Executa a avaliação ASR em batch e persiste predições (JSONL) e sumário (JSON).

    Quando `config.dry_run=True`, valida toda a configuração e retorna o plano de execução
    sem exigir PyTorch/GPU ou download do modelo.
    """
    config.validate()

    if config.dry_run:
        return {
            "mode": "dry_run",
            "status": "validated",
            "config": asdict(config),
            "expected_artifacts": [
                str(Path(config.output_dir) / "predictions.jsonl"),
                str(Path(config.output_dir) / "summary.json"),
            ],
        }

    try:
        import torch
        from datasets import Audio, load_dataset
        from tqdm import tqdm
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Dependências de inferência não instaladas. "
            "Instale com: pip install -r requirements.txt"
        ) from exc

    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = bool(config.fp16 and device == "cuda")
    torch_dtype = torch.float16 if use_fp16 else torch.float32

    start_time = time.perf_counter()

    processor = WhisperProcessor.from_pretrained(config.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(
        config.model_id,
        torch_dtype=torch_dtype,
    )
    model.to(device)
    model.eval()

    dataset = load_dataset(
        config.dataset_id,
        split=config.split,
        trust_remote_code=True,
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=config.sampling_rate))

    if config.max_samples is not None:
        limit = min(config.max_samples, len(dataset))
        dataset = dataset.select(range(limit))

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"

    references: list[str] = []
    predictions: list[str] = []

    with predictions_path.open("w", encoding="utf-8") as pred_file:
        with torch.no_grad():
            for start_idx in tqdm(
                range(0, len(dataset), config.batch_size),
                desc=f"Avaliando {config.model_id}",
            ):
                end_idx = min(start_idx + config.batch_size, len(dataset))
                batch = dataset[start_idx:end_idx]
                audio_arrays = [a["array"] for a in batch["audio"]]
                batch_refs = [str(t) for t in batch["text"]]

                inputs = processor.feature_extractor(
                    audio_arrays,
                    sampling_rate=config.sampling_rate,
                    return_tensors="pt",
                    return_attention_mask=True,
                )
                input_features = inputs.input_features.to(device=device, dtype=torch_dtype)
                attention_mask = inputs.attention_mask.to(device=device)

                predicted_ids = model.generate(
                    input_features,
                    attention_mask=attention_mask,
                    language=config.language,
                    task=config.task,
                )
                batch_preds = processor.batch_decode(predicted_ids, skip_special_tokens=True)

                for offset, (ref_text, pred_text) in enumerate(zip(batch_refs, batch_preds)):
                    rec = {
                        "id": f"utt_{start_idx + offset:05d}",
                        "reference": ref_text,
                        "prediction": pred_text,
                    }
                    pred_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    references.append(ref_text)
                    predictions.append(pred_text)

    elapsed_sec = time.perf_counter() - start_time
    raw_metrics = compute_corpus_metrics(references, predictions)
    norm_metrics = compute_corpus_metrics(
        references,
        predictions,
        normalizer=lambda s: normalize_text(s, PRESET_STANDARD_PTBR),
    )

    summary = {
        "mode": "evaluation",
        "config": asdict(config),
        "device": device,
        "fp16_active": use_fp16,
        "elapsed_seconds": round(elapsed_sec, 2),
        "metrics_raw": raw_metrics.to_dict(),
        "metrics_standard_ptbr": norm_metrics.to_dict(),
        "artifacts": {
            "predictions_jsonl": str(predictions_path),
            "summary_json": str(summary_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
