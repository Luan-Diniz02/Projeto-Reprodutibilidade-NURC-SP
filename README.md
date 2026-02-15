# 🎙️ Análise de Modelos de Fala (ASR) com OpenAI Whisper & Python

![Python](https://img.shields.io/badge/Python-3.10-blue)
![AI](https://img.shields.io/badge/Model-OpenAI_Whisper-green)
![Data](https://img.shields.io/badge/Focus-Data_Analysis-orange)

> **Resumo Técnico:** Implementação e validação de modelos de Reconhecimento Automático de Fala (ASR), com foco na performance do **Distil-Whisper (OpenAI)** e Wav2Vec2. O projeto envolveu pipeline de processamento de dados em **Python**, uso de **GPU** para inferência e análise comparativa de métricas de erro (WER).

---

# Análise de Reprodutibilidade de Modelos ASR (Lima et al., 2024)

Este repositório documenta o projeto de reprodução científica conduzido por **Luan Pereira Diniz** (Unifesspa) na disciplina de Aprendizagem de Máquina. O foco é o artigo "A Large Dataset of Spontaneous Speech with the Accent Spoken in São Paulo for Automatic Speech Recognition Evaluation" [1].

## 1. Referência do Artigo

- **Título:** "A Large Dataset of Spontaneous Speech with the Accent Spoken in São Paulo for Automatic Speech Recognition Evaluation"
- **Autores:** Rodrigo Lima, Sidney E. Leal, Arnaldo Candido Junior e Sandra M. Aluísio (2024)
- **Link:** https://sol.sbc.org.br/index.php/bracis/article/view/33550

## 2. Resumo do Projeto

O objetivo foi reavaliar os resultados de Reconhecimento Automático de Fala (ASR) apresentados por Lima et al. (2024). Em razão das limitações de infraestrutura, concentrou-se na validação dos modelos pré-treinados disponibilizados pelos autores, reproduzindo as métricas de inferência.

### Principais desafios

- **Barreira de hardware:** o treinamento original utilizou GPUs NVIDIA DGX A100 80 GB; reexecutar o processo no Google Colab (GPU T4 15 GB) mostrou-se inviável.
- **Artefatos ausentes:** os modelos Wav2Vec2-NURC-SP não estavam acessíveis via Hugging Face, tornando impossível validar metade dos resultados.
- **Forense de código:** os modelos Distil-Whisper estavam disponíveis. Ao analisar o script oficial `7-fine_tune.py`, foi possível reconstruir uma pipeline de validação alinhada ao artigo.

## 3. Conteúdo do Repositório

- `SBC_Conferences_Template___Reprodutibilidade.pdf` — relatório técnico final com metodologia, análise e conclusões.
- `Notebooks/reprodução_distil_whisper_nurc_sp_fine_tuned + logs.ipynb` — notebook Colab que valida o modelo fine-tuned (Modelo 4) com logs e métricas.
- `Notebooks/reprodução_distil_whisper_nurc_sp + logs.ipynb` — notebook Colab que valida o modelo base (Modelo 3).
- `requirements.txt` — dependências Python necessárias para replicar os experimentos de inferência.
- `README.md` — este documento de orientação.

## 4. Como Reproduzir a Validação

### 4.1 Ambiente

- Utilize o Google Colab (GPU T4) ou outra máquina com GPU equivalente.
- Instale as dependências com `pip install -r requirements.txt` para replicar a stack utilizada.

### 4.2 Execução dos notebooks

1. **Modelo fine-tuned:** abra `reprodução_distil_whisper_nurc_sp_fine_tuned + logs.ipynb`, selecione GPU e execute todas as células. O WER esperado é **24.196 %**.
2. **Modelo base:** abra `reprodução_distil_whisper_nurc_sp + logs.ipynb`, selecione GPU e execute todas as células. O WER esperado é **33.863 %**.

> Os notebooks incluem logs e saídas originais para referência.

## 5. Resultados da Validação

| Modelo                     | WER (artigo) | WER reproduzido | Status                                |
|---------------------------|--------------|-----------------|---------------------------------------|
| Wav2Vec2-NURC-SP-1        | 43.44 %      | —               | Não validado (modelo indisponível)    |
| Wav2Vec2-NURC-SP-2        | 33.73 %      | —               | Não validado (modelo indisponível)    |
| Distil-Whisper-NURC-SP    | 36.25 %      | 33.863 %        | Discrepância de −2.387 p.p.           |
| Distil-Whisper-Fine-Tuned | 24.22 %      | 24.196 %        | Diferença de −0.024 p.p. (validado)   |

### Conclusões

- A métrica principal (WER do modelo fine-tuned) foi reproduzida com precisão, confirmando o resultado do artigo.
- O modelo base apresentou desempenho superior ao reportado, sugerindo variações de ambiente ou atualizações de dependências.
- A impossibilidade de validar os modelos Wav2Vec2 destaca carências de disponibilização de artefatos pelos autores.

## 6. Referências

[1] Lima, R., Leal, S. E., Candido Junior, A., & Aluísio, S. M. (2024). *A Large Dataset of Spontaneous Speech with the Accent Spoken in São Paulo for Automatic Speech Recognition Evaluation*. BRACIS 2024.
