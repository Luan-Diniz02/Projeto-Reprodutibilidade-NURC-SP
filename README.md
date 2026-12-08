# Reprodutibilidade e Auditoria ASR — Corpus NURC-SP (Lima et al., 2024)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![ASR](https://img.shields.io/badge/ASR-Distil--Whisper%20%7C%20Hugging%20Face-2EA043)
![Tests](https://img.shields.io/badge/Tests-22%20passing-3FB950)
![License](https://img.shields.io/badge/License-MIT-blue)

Auditoria técnica e pipeline reprodutível de avaliação de modelos de **Reconhecimento Automático de Fala (ASR)** para Português Brasileiro espontâneo, reproduzindo os experimentos do artigo *"A Large Dataset of Spontaneous Speech with the Accent Spoken in São Paulo for Automatic Speech Recognition Evaluation"* (BRACIS 2024) [1].

Além dos notebooks originais executados em GPU (Google Colab T4), o repositório entrega um **pacote Python modular (`nurc_asr`)**, uma **CLI auditável**, cálculo exato de **WER / CER / decomposição S-D-I**, análise de sensibilidade à **normalização textual PT-BR** e geração automatizada de gráficos a partir de uma fonte única de verdade (`results/benchmark_results.json`).

---

## Demonstração Visual

### Fluxo da CLI (`report` + `analyze`)
![Demonstração da CLI nurc-asr](docs/images/cli_demo.gif)

### Comparativo de WER: Artigo Original vs. Reprodução
![Comparativo WER Artigo vs Reprodução](docs/images/wer_comparison.png)

### Impacto do Fine-Tuning e Scorecard de Reprodutibilidade
| Impacto do Fine-Tuning (Base → Fine-Tuned) | Scorecard de Reprodutibilidade Científica |
| :---: | :---: |
| ![Impacto do Fine-Tuning](docs/images/finetuning_impact.png) | ![Scorecard de Reprodutibilidade](docs/images/reproducibility_matrix.png) |

---

## Resultados Auditados

Avaliação conduzida sobre o split `test` do dataset [`RodrigoLimaRFL/nurc-sp-hugging-face`](https://huggingface.co/datasets/RodrigoLimaRFL/nurc-sp-hugging-face) seguindo o script oficial `7-fine_tune.py` [4]:

| Modelo | Repositório Hugging Face | WER (Artigo) | WER (Reproduzido) | Delta (p.p.) | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Wav2Vec2-NURC-SP-1** | `sidleal/Wav2Vec2-NURC-SP-1` | 43.44% | — | — | Indisponível (sem pesos) |
| **Wav2Vec2-NURC-SP-2** | `sidleal/Wav2Vec2-NURC-SP-2` | 33.73% | — | — | Indisponível (sem pesos) |
| **Distil-Whisper-NURC-SP (Base)** | `RodrigoLimaRFL/distil-large-nurc-sp` | 36.25% | **33.063%** | −3.187 p.p. | Discrepância (melhor que artigo) |
| **Distil-Whisper-NURC-SP (Fine-Tuned)** | `RodrigoLimaRFL/distil-whisper-nurc-sp-fine-tuned` | 24.22% | **24.196%** | **−0.024 p.p.** | **Validado** |

> **Ganho do Fine-Tuning:** no artigo, o ajuste fino reduziu o WER em **12.03 p.p.** (−33.19% relativo). Na reprodução auditada, a redução foi de **8.867 p.p.** (−26.82% relativo, de `33.063%` para `24.196%`), confirmando a eficácia expressiva da adaptação ao português espontâneo de São Paulo.
>
> **Nota de Errata:** o relatório acadêmico submetido em [docs/relatorio_reprodutibilidade_sbc.pdf](docs/relatorio_reprodutibilidade_sbc.pdf) transcreveu o WER do modelo base como `33.863%`. A auditoria dos logs gravados na célula 12 de [notebooks/eval_distil_whisper_base.ipynb](notebooks/eval_distil_whisper_base.ipynb) confirmou o valor exato **`33.06290518266155%` (`33.063%`)**, adotado em todo o código, tabelas e gráficos deste repositório.

---

## Principais Decisões de Engenharia

- **Fonte única de verdade (`results/benchmark_results.json`):** tabelas da CLI, testes de integridade e gráficos em `docs/images/` leem o mesmo arquivo JSON, evitando números divergentes na documentação.
- **Núcleo de métricas livre de GPU (`src/nurc_asr/metrics.py`):** alinhamento exato por programação dinâmica (Levenshtein com backtrace) calculando WER de corpus, CER e contagens **Hits / Substituições / Deleções / Inserções (S/D/I)** sem exigir PyTorch para testes locais.
- **Análise de sensibilidade à normalização PT-BR (`src/nurc_asr/normalization.py` e `error_analysis.py`):** compara o impacto de três perfis (`raw`, `standard_ptbr` e `spontaneous_ptbr`, removendo anotações NURC como `((riso))`, `/`, `::` e hesitações como `éh`, `ah`, `hm`), permitindo testar quantitativamente uma das hipóteses levantadas para a discrepância do modelo base.
- **Pipeline de inferência em batch (`src/nurc_asr/evaluate.py`):** substitui a inferência amostra-a-amostra dos notebooks originais por avaliação em batch com `attention_mask`, `fp16` em GPU, semente determinística (`--seed`), `trust_remote_code=True`, modo `--dry-run` e exportação persistente em `predictions.jsonl` + `summary.json`.

---

## Estrutura do Repositório

```text
Projeto-Reprodutibilidade-NURC-SP/
├── docs/
│   ├── images/                              # Gráficos PNG e GIF da CLI gerados via script
│   └── relatorio_reprodutibilidade_sbc.pdf  # Relatório técnico original (formato SBC)
├── examples/
│   └── sample_predictions.jsonl             # Amostra ilustrativa PT-BR para testar a CLI `analyze`
├── notebooks/
│   ├── eval_distil_whisper_base.ipynb       # Notebook Colab limpo com log original (33.063%)
│   └── eval_distil_whisper_finetuned.ipynb  # Notebook Colab limpo com log original (24.196%)
├── results/
│   └── benchmark_results.json               # Registro estruturado dos resultados e ambiente
├── scripts/
│   └── generate_visuals.py                  # Script reprodutível de gráficos e GIF
├── src/nurc_asr/
│   ├── __init__.py
│   ├── __main__.py                          # Entrypoint `python -m nurc_asr`
│   ├── benchmark.py                         # Carregamento, deltas e scorecard
│   ├── cli.py                               # CLI (`report`, `analyze`, `evaluate`)
│   ├── error_analysis.py                    # Decomposição S/D/I e sensibilidade à normalização
│   ├── evaluate.py                          # Runner de inferência em batch (GPU/CPU)
│   ├── metrics.py                           # WER, CER e alinhamento de Levenshtein
│   └── normalization.py                     # Presets de normalização PT-BR / fala espontânea
├── tests/
│   ├── test_benchmark_and_cli.py            # Testes de benchmark, error_analysis, dry-run e CLI
│   ├── test_metrics.py                      # Testes de WER, CER, S/D/I e edge cases
│   ├── test_normalization.py                # Testes dos perfis de normalização PT-BR
│   └── test_notebooks_integrity.py          # Validação JSON, sintaxe e logs dos notebooks
├── LICENSE
├── pyproject.toml
├── requirements.txt                         # Stack de inferência (GPU / Google Colab)
└── requirements-dev.txt                     # Stack leve para testes e geração de gráficos (CPU)
```

---

## Instalação e Execução

### 1. Ambiente local (CPU — CLI, análise, gráficos e testes)

```bash
git clone https://github.com/Luan-Diniz02/Projeto-Reprodutibilidade-NURC-SP.git
cd Projeto-Reprodutibilidade-NURC-SP

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt
pip install -e .
```

### 2. Comandos da CLI (`nurc-asr` ou `python -m nurc_asr`)

```bash
# Exibir tabela comparativa auditada e scorecard de reprodutibilidade
python -m nurc_asr report

# Analisar um arquivo predictions.jsonl (WER/CER em 3 perfis + top confusões S/D/I)
python -m nurc_asr analyze examples/sample_predictions.jsonl

# Validar o plano de inferência em batch sem baixar modelos nem exigir GPU
python -m nurc_asr evaluate --model finetuned --batch-size 16 --dry-run
```

### 3. Inferência completa em GPU (local ou Google Colab)

```bash
pip install -r requirements.txt

# Modelo fine-tuned (RodrigoLimaRFL/distil-whisper-nurc-sp-fine-tuned)
python -m nurc_asr evaluate --model finetuned --batch-size 8 --output-dir outputs/finetuned

# Modelo base (RodrigoLimaRFL/distil-large-nurc-sp)
python -m nurc_asr evaluate --model base --batch-size 8 --output-dir outputs/base
```

Também é possível reproduzir diretamente pelos notebooks originais limpos no Google Colab (GPU T4):
- [notebooks/eval_distil_whisper_finetuned.ipynb](notebooks/eval_distil_whisper_finetuned.ipynb) — WER gravado: **24.196%**
- [notebooks/eval_distil_whisper_base.ipynb](notebooks/eval_distil_whisper_base.ipynb) — WER gravado: **33.063%**

### 4. Regerar gráficos e GIF demonstrativo

```bash
python scripts/generate_visuals.py
```

### 5. Executar a suíte de testes automatizados

```bash
# Usando unittest (biblioteca padrão)
PYTHONPATH=src python -m unittest discover -s tests -v

# Ou usando pytest (se instalado via requirements-dev.txt)
pytest -v
```

---

## Referências

1. Lima, R., Leal, S. E., Candido Junior, A., & Aluísio, S. M. (2024). *A Large Dataset of Spontaneous Speech with the Accent Spoken in São Paulo for Automatic Speech Recognition Evaluation*. Anais da XXXIV Brazilian Conference on Intelligent Systems (BRACIS). [SOL/SBC](https://sol.sbc.org.br/index.php/bracis/article/view/33550).
2. Leal, S. (2024). *Wav2Vec2-NURC-SP-1* e *Wav2Vec2-NURC-SP-2*. Hugging Face Hub.
3. Lima, R. (2024). *Distil-Whisper-NURC-SP-Docker* (`7-fine_tune.py`). [GitHub](https://github.com/RodrigoLimaRFL/Distil-Whisper-NURC-SP-Docker).

---

## Licença

Distribuído sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.
