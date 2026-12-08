"""Cálculo exato de métricas ASR (WER, CER e decomposição S/D/I) sem dependências pesadas."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

EditOp = tuple[str, str, str]  # (op: 'eq'|'sub'|'del'|'ins', ref_token, hyp_token)


@dataclass(frozen=True)
class AlignmentCounts:
    """Contagens de alinhamento de Levenshtein entre referência e hipótese."""

    hits: int
    substitutions: int
    deletions: int
    insertions: int
    ref_length: int

    @property
    def total_errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        if self.ref_length == 0:
            return 0.0 if self.insertions == 0 else 1.0
        return self.total_errors / self.ref_length


@dataclass(frozen=True)
class CorpusMetrics:
    """Métricas agregadas em nível de corpus para avaliação ASR."""

    wer: float
    cer: float
    hits: int
    substitutions: int
    deletions: int
    insertions: int
    total_ref_words: int
    total_ref_chars: int
    num_utterances: int

    @property
    def wer_percent(self) -> float:
        return self.wer * 100.0

    @property
    def cer_percent(self) -> float:
        return self.cer * 100.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "wer": round(self.wer, 6),
            "wer_percent": round(self.wer_percent, 3),
            "cer": round(self.cer, 6),
            "cer_percent": round(self.cer_percent, 3),
            "hits": self.hits,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "total_ref_words": self.total_ref_words,
            "total_ref_chars": self.total_ref_chars,
            "num_utterances": self.num_utterances,
        }


def align_tokens(
    ref_tokens: Sequence[str], hyp_tokens: Sequence[str]
) -> tuple[AlignmentCounts, list[EditOp]]:
    """Alinha duas sequências via programação dinâmica (distância de Levenshtein).

    Retorna as contagens (H, S, D, I) e a lista de operações de edição alinhadas.
    """
    n = len(ref_tokens)
    m = len(hyp_tokens)

    # dp[i][j] = custo mínimo para alinhar ref[:i] com hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "ins"

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp_tokens[j - 1]
            if r_tok == h_tok:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "eq"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    back[i][j] = "sub"
                elif best == del_cost:
                    back[i][j] = "del"
                else:
                    back[i][j] = "ins"

    ops: list[EditOp] = []
    hits = subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "eq":
            hits += 1
            ops.append(("eq", ref_tokens[i - 1], hyp_tokens[j - 1]))
            i -= 1
            j -= 1
        elif op == "sub":
            subs += 1
            ops.append(("sub", ref_tokens[i - 1], hyp_tokens[j - 1]))
            i -= 1
            j -= 1
        elif op == "del":
            dels += 1
            ops.append(("del", ref_tokens[i - 1], ""))
            i -= 1
        else:  # "ins"
            ins += 1
            ops.append(("ins", "", hyp_tokens[j - 1]))
            j -= 1

    ops.reverse()
    counts = AlignmentCounts(
        hits=hits,
        substitutions=subs,
        deletions=dels,
        insertions=ins,
        ref_length=n,
    )
    return counts, ops


def compute_utterance_wer(
    reference: str,
    prediction: str,
    normalizer: Callable[[str], str] | None = None,
) -> AlignmentCounts:
    """Calcula alinhamento em nível de palavra (WER) para um único enunciado."""
    ref_text = normalizer(reference) if normalizer else reference
    hyp_text = normalizer(prediction) if normalizer else prediction
    counts, _ = align_tokens(ref_text.split(), hyp_text.split())
    return counts


def compute_corpus_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    normalizer: Callable[[str], str] | None = None,
) -> CorpusMetrics:
    """Calcula WER, CER e contagens S/D/I agregadas sobre todo o corpus.

    Segue a definição padrão de WER de corpus (equivalente ao `jiwer`/`evaluate`):
    WER = (sum(S) + sum(D) + sum(I)) / sum(N_ref).
    """
    if len(references) != len(predictions):
        raise ValueError(
            f"Número de referências ({len(references)}) difere do número de predições ({len(predictions)})."
        )
    if len(references) == 0:
        raise ValueError("As listas de referências e predições não podem estar vazias.")

    total_hits = 0
    total_subs = 0
    total_dels = 0
    total_ins = 0
    total_ref_words = 0

    total_char_errors = 0
    total_ref_chars = 0

    for ref, hyp in zip(references, predictions):
        ref_proc = normalizer(ref) if normalizer else ref
        hyp_proc = normalizer(hyp) if normalizer else hyp

        w_counts, _ = align_tokens(ref_proc.split(), hyp_proc.split())
        total_hits += w_counts.hits
        total_subs += w_counts.substitutions
        total_dels += w_counts.deletions
        total_ins += w_counts.insertions
        total_ref_words += w_counts.ref_length

        c_counts, _ = align_tokens(list(ref_proc), list(hyp_proc))
        total_char_errors += c_counts.total_errors
        total_ref_chars += c_counts.ref_length

    total_word_errors = total_subs + total_dels + total_ins
    wer = (
        (0.0 if total_word_errors == 0 else 1.0)
        if total_ref_words == 0
        else total_word_errors / total_ref_words
    )
    cer = (
        (0.0 if total_char_errors == 0 else 1.0)
        if total_ref_chars == 0
        else total_char_errors / total_ref_chars
    )

    return CorpusMetrics(
        wer=wer,
        cer=cer,
        hits=total_hits,
        substitutions=total_subs,
        deletions=total_dels,
        insertions=total_ins,
        total_ref_words=total_ref_words,
        total_ref_chars=total_ref_chars,
        num_utterances=len(references),
    )
