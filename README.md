# Reprodutibilidade ASR — Corpus NURC-SP (Lima et al., 2024)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![ASR](https://img.shields.io/badge/ASR-Distil--Whisper%20%7C%20Hugging%20Face-2EA043)
![Tests](https://img.shields.io/badge/Tests-22%20passing-3FB950)
![License](https://img.shields.io/badge/License-MIT-blue)

![Demonstração da CLI nurc-asr](docs/images/cli_demo.gif)

## Sobre o Projeto

Pipeline reprodutível e auditoria científica de modelos de **Reconhecimento Automático de Fala (ASR)** para Português Brasileiro espontâneo, validando os resultados de Lima et al. (2024) no corpus **NURC-SP** [1]. Destinado a pesquisadores e engenheiros de ML que precisam reproduzir métricas de referência, inspecionar discrepâncias entre artefatos publicados e analisar erros de transcrição em fala espontânea.

## Funcionalidades

- **Relatório auditado via CLI:** exibe a tabela comparativa entre artigo e reprodução, ganhos do fine-tuning e scorecard de reprodutibilidade.
- **Avaliação ASR em batch:** executa inferência configurável (GPU ou CPU) no split `test` do NURC-SP, com suporte a validação prévia em modo `--dry-run` e exportação das transcrições.
- **Análise de erros e normalização PT-BR:** calcula WER, CER e decomposição em substituições, deleções e inserções (S/D/I) sob três perfis textuais (`raw`, `standard_ptbr` e `spontaneous_ptbr`), listando as confusões mais frequentes.
- **Geração automatizada de gráficos:** produz os comparativos de WER, impacto do fine-tuning, scorecard e GIF demonstrativo diretamente dos dados registrados.
- **Notebooks de referência:** mantém os notebooks Colab executados em GPU T4 ([base](notebooks/eval_distil_whisper_base.ipynb) e [fine-tuned](notebooks/eval_distil_whisper_finetuned.ipynb)) e o [relatório técnico SBC](docs/relatorio_reprodutibilidade_sbc.pdf).

## Resultados e Gráficos

Avaliação no split `test` de [`RodrigoLimaRFL/nurc-sp-hugging-face`](https://huggingface.co/datasets/RodrigoLimaRFL/nurc-sp-hugging-face) seguindo o script oficial `7-fine_tune.py` [3]:

| Modelo | Repositório Hugging Face | WER (Artigo) | WER (Reproduzido) | Delta (p.p.) | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Wav2Vec2-NURC-SP-1** | `sidleal/Wav2Vec2-NURC-SP-1` | 43.44% | — | — | Indisponível (sem pesos) |
| **Wav2Vec2-NURC-SP-2** | `sidleal/Wav2Vec2-NURC-SP-2` | 33.73% | — | — | Indisponível (sem pesos) |
| **Distil-Whisper-NURC-SP (Base)** | `RodrigoLimaRFL/distil-large-nurc-sp` | 36.25% | **33.063%** | −3.187 p.p. | Discrepância (melhor que artigo) |
| **Distil-Whisper-NURC-SP (Fine-Tuned)** | `RodrigoLimaRFL/distil-whisper-nurc-sp-fine-tuned` | 24.22% | **24.196%** | **−0.024 p.p.** | **Validado** |

O fine-tuning reduziu o WER em **8.867 p.p.** (−26.82% relativo na reprodução, contra −12.03 p.p. / −33.19% no artigo), confirmando o ganho da adaptação ao português espontâneo de São Paulo.

| Comparativo WER | Impacto do Fine-Tuning |
| :---: | :---: |
| ![Comparativo WER Artigo vs Reprodução](docs/images/wer_comparison.png) | ![Impacto do Fine-Tuning](docs/images/finetuning_impact.png) |

<details>
<summary>Scorecard de Reprodutibilidade Científica</summary>

![Scorecard de Reprodutibilidade](docs/images/reproducibility_matrix.png)

</details>

## Arquitetura e Destaques Técnicos

**Stack principal:** Python 3.10+, PyTorch + Hugging Face (`transformers`, `datasets`, `evaluate`) para inferência ASR, Pillow/NumPy para visualização e `unittest`/`pytest` para testes. Dependências separadas entre `requirements.txt` (GPU/inferência) e `requirements-dev.txt` (CPU/desenvolvimento).

- **Fonte única de verdade (`results/benchmark_results.json`):** CLI, testes e gerador de gráficos consomem o mesmo registro estruturado, evitando divergências entre código e documentação.
- **Núcleo de métricas sem dependência de GPU (`nurc_asr.metrics`):** alinhamento exato por programação dinâmica (Levenshtein com backtrace) calculando WER de corpus, CER e contagens S/D/I em Python puro.
- **Sensibilidade à normalização PT-BR (`nurc_asr.normalization` e `error_analysis`):** isola o impacto de pontuação, caixa, marcações NURC (`((riso))`, `/`, `::`) e hesitações (`éh`, `ah`, `hm`) no cálculo de WER.
- **Inferência reprodutível em batch (`nurc_asr.evaluate`):** usa `attention_mask`, precisão `fp16` em CUDA, semente fixa (`--seed`), `trust_remote_code=True` e persistência em `predictions.jsonl` + `summary.json`.
- **Verificação automatizada (`tests/`):** 22 testes cobrindo métricas, normalização, CLI, modo `--dry-run`, integridade JSON/sintática dos notebooks e preservação dos logs originais de WER.

## Como Instalar e Executar

**Pré-requisitos:** Python 3.10+ (e GPU NVIDIA com CUDA opcional para inferência completa).

### 1. Instalação local (CPU — CLI, análise, gráficos e testes)

```bash
git clone https://github.com/Luan-Diniz02/Projeto-Reprodutibilidade-NURC-SP.git
cd Projeto-Reprodutibilidade-NURC-SP

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\Activate.ps1   # Windows (PowerShell)

pip install -r requirements-dev.txt
pip install -e .
```

### 2. Comandos da CLI

```bash
# Relatório comparativo e scorecard de reprodutibilidade
python -m nurc_asr report

# Análise de erros e sensibilidade à normalização em JSONL
python -m nurc_asr analyze examples/sample_predictions.jsonl

# Validação do plano de inferência sem baixar modelo ou exigir GPU
python -m nurc_asr evaluate --model finetuned --batch-size 16 --dry-run
```

### 3. Inferência completa em GPU

```bash
pip install -r requirements.txt

python -m nurc_asr evaluate --model finetuned --batch-size 8 --output-dir outputs/finetuned
python -m nurc_asr evaluate --model base --batch-size 8 --output-dir outputs/base
```

### 4. Gráficos e testes

```bash
# Regerar gráficos e GIF em docs/images/
python scripts/generate_visuals.py

# Executar testes (unittest ou pytest)
PYTHONPATH=src python -m unittest discover -s tests -v
pytest -v
```

## Referências

1. Lima, R., Leal, S. E., Candido Junior, A., & Aluísio, S. M. (2024). *A Large Dataset of Spontaneous Speech with the Accent Spoken in São Paulo for Automatic Speech Recognition Evaluation*. BRACIS 2024 (SBC). [SOL/SBC](https://sol.sbc.org.br/index.php/bracis/article/view/33550).
2. Leal, S. (2024). *Wav2Vec2-NURC-SP-1* e *Wav2Vec2-NURC-SP-2*. Hugging Face Hub.
3. Lima, R. (2024). *Distil-Whisper-NURC-SP-Docker* (`7-fine_tune.py`). [GitHub](https://github.com/RodrigoLimaRFL/Distil-Whisper-NURC-SP-Docker).

## Licença

MIT — consulte [LICENSE](LICENSE).
