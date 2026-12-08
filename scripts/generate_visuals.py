"""Gera gráficos de resultados e GIF demonstrativo da CLI em docs/images/.

Todos os números são lidos diretamente de results/benchmark_results.json e das
funções reais do pacote nurc_asr (sem valores hardcoded).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nurc_asr.benchmark import (  # noqa: E402
    compute_finetuning_gain,
    format_benchmark_report,
    load_benchmark_data,
    parse_model_benchmarks,
)
from nurc_asr.error_analysis import (  # noqa: E402
    analyze_predictions,
    format_error_analysis,
    load_predictions_jsonl,
)

# Paleta escura limpa (estilo GitHub Dark)
BG = (13, 17, 23)
CARD = (22, 27, 34)
BORDER = (48, 54, 61)
GRID = (33, 38, 45)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
AMBER = (210, 153, 34)
RED = (248, 81, 73)
PURPLE = (188, 140, 255)
CYAN = (57, 197, 207)


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str]
    if mono:
        candidates = [
            "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def generate_wer_comparison(out_path: Path, data: dict) -> None:
    """Gráfico 1: Comparativo WER Artigo vs. Reproduzido (todos os 4 modelos)."""
    scale = 2
    w, h = 1200 * scale, 640 * scale
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(28 * scale, bold=True)
    f_sub = load_font(15 * scale)
    f_label = load_font(16 * scale, bold=True)
    f_small = load_font(13 * scale)
    f_val = load_font(14 * scale, bold=True)

    # Cabeçalho
    draw.text((48 * scale, 32 * scale), "Comparativo WER: Artigo Original vs. Reprodução", font=f_title, fill=TEXT)
    draw.text(
        (48 * scale, 70 * scale),
        "NURC-SP Audio Corpus (split test) — Lima et al. (2024) | Menor WER indica melhor desempenho",
        font=f_sub,
        fill=MUTED,
    )

    # Legenda
    leg_y = 108 * scale
    legend_items = [
        (BLUE, "Artigo Original (Lima et al., 2024)"),
        (GREEN, "Reproduzido (Validado)"),
        (AMBER, "Reproduzido (Discrepância)"),
        (RED, "Artefato Indisponível no HF Hub"),
    ]
    lx = 48 * scale
    for color, label in legend_items:
        draw_rounded_rect(draw, (lx, leg_y + 4 * scale, lx + 16 * scale, leg_y + 20 * scale), 4 * scale, color)
        draw.text((lx + 24 * scale, leg_y + 2 * scale), label, font=f_small, fill=TEXT)
        lx += (int(draw.textlength(label, font=f_small)) + 48 * scale)

    # Área do gráfico
    chart_left = 405 * scale
    chart_right = 1135 * scale
    chart_top = 155 * scale
    chart_bottom = 555 * scale
    max_wer = 50.0

    draw_rounded_rect(draw, (36 * scale, chart_top - 12 * scale, 1164 * scale, chart_bottom + 42 * scale), 14 * scale, CARD, BORDER, 2)

    # Grade vertical (0% a 50%)
    for tick in range(0, 55, 10):
        x = int(chart_left + (tick / max_wer) * (chart_right - chart_left))
        draw.line([(x, chart_top), (x, chart_bottom)], fill=GRID, width=2)
        tick_txt = f"{tick}%"
        tw = draw.textlength(tick_txt, font=f_small)
        draw.text((x - tw / 2, chart_bottom + 10 * scale), tick_txt, font=f_small, fill=MUTED)

    models = parse_model_benchmarks(data)
    row_h = (chart_bottom - chart_top) // len(models)

    for idx, m in enumerate(models):
        ry = chart_top + idx * row_h + 14 * scale
        # Nome do modelo + família
        draw.text((54 * scale, ry + 8 * scale), m.name, font=f_label, fill=TEXT)
        draw.text((54 * scale, ry + 34 * scale), f"HF: {m.hf_repo}", font=load_font(12 * scale), fill=MUTED)

        # Barra 1: Artigo
        bar_h = 24 * scale
        paper_w = int((m.paper_wer / max_wer) * (chart_right - chart_left))
        draw_rounded_rect(draw, (chart_left, ry + 6 * scale, chart_left + paper_w, ry + 6 * scale + bar_h), 5 * scale, BLUE)
        draw.text((chart_left + paper_w + 10 * scale, ry + 8 * scale), f"{m.paper_wer:.2f}%", font=f_val, fill=BLUE)

        # Barra 2: Reproduzido ou indisponível
        y2 = ry + 38 * scale
        if m.reproduced_wer is not None:
            repro_color = GREEN if m.status == "validated" else AMBER
            repro_w = int((m.reproduced_wer / max_wer) * (chart_right - chart_left))
            draw_rounded_rect(draw, (chart_left, y2, chart_left + repro_w, y2 + bar_h), 5 * scale, repro_color)
            delta = m.delta_pp or 0.0
            tag = "Validado" if m.status == "validated" else "Melhor que artigo"
            draw.text(
                (chart_left + repro_w + 10 * scale, y2 + 2 * scale),
                f"{m.reproduced_wer:.3f}%  ({delta:+.3f} p.p. · {tag})",
                font=f_val,
                fill=repro_color,
            )
        else:
            pill_w = 275 * scale
            draw_rounded_rect(draw, (chart_left, y2, chart_left + pill_w, y2 + bar_h), 5 * scale, (55, 24, 28), RED, 2)
            draw.text((chart_left + 12 * scale, y2 + 3 * scale), "Sem pesos no Hugging Face", font=f_small, fill=RED)

    draw.text(
        (48 * scale, 608 * scale),
        "Fonte: results/benchmark_results.json (logs reais executados em GPU T4 · Python 3.12 · transformers 4.57.1)",
        font=f_small,
        fill=MUTED,
    )

    img = img.resize((1200, 640), Image.Resampling.LANCZOS)
    img.save(out_path, format="PNG", optimize=True)


def generate_finetuning_impact(out_path: Path, data: dict) -> None:
    """Gráfico 2: Impacto do Fine-Tuning (Base -> Fine-Tuned) no Artigo vs. Reprodução."""
    scale = 2
    w, h = 1200 * scale, 560 * scale
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(28 * scale, bold=True)
    f_sub = load_font(15 * scale)
    f_h2 = load_font(18 * scale, bold=True)
    f_big = load_font(30 * scale, bold=True)
    f_val = load_font(15 * scale, bold=True)
    f_small = load_font(13 * scale)

    models = parse_model_benchmarks(data)
    gain = compute_finetuning_gain(models)

    draw.text((48 * scale, 32 * scale), "Impacto do Fine-Tuning no Distil-Whisper (NURC-SP)", font=f_title, fill=TEXT)
    draw.text(
        (48 * scale, 70 * scale),
        "Redução absoluta (p.p.) e relativa (%) do WER entre o modelo base e o modelo ajustado no corpus paulista",
        font=f_sub,
        fill=MUTED,
    )

    panels = [
        (
            "Artigo Original (Lima et al., 2024)",
            gain.paper_base_wer,
            gain.paper_ft_wer,
            f"-{gain.paper_abs_gain_pp:.2f} p.p.",
            f"-{gain.paper_rel_gain_percent:.2f}% relativo",
            BLUE,
            48 * scale,
        ),
        (
            "Reprodução Auditada (GPU T4)",
            gain.repro_base_wer,
            gain.repro_ft_wer,
            f"-{gain.repro_abs_gain_pp:.3f} p.p.",
            f"-{gain.repro_rel_gain_percent:.2f}% relativo",
            GREEN,
            616 * scale,
        ),
    ]

    max_wer = 45.0
    for title, base_wer, ft_wer, abs_txt, rel_txt, accent, x0 in panels:
        pw = 536 * scale
        draw_rounded_rect(draw, (x0, 118 * scale, x0 + pw, 505 * scale), 14 * scale, CARD, BORDER, 2)
        draw.text((x0 + 26 * scale, 138 * scale), title, font=f_h2, fill=TEXT)

        # Badge de ganho no topo direito do card
        badge_box = (x0 + 26 * scale, 178 * scale, x0 + pw - 26 * scale, 248 * scale)
        draw_rounded_rect(draw, badge_box, 10 * scale, (26, 36, 48), accent, 2)
        draw.text((x0 + 44 * scale, 192 * scale), abs_txt, font=f_big, fill=accent)
        draw.text((x0 + 250 * scale, 204 * scale), f"Redução de erro ({rel_txt})", font=f_val, fill=TEXT)

        # Barras verticais Base vs Fine-Tuned
        base_y = 445 * scale
        max_bar_h = 155 * scale
        bar_w = 135 * scale

        bx1 = x0 + 95 * scale
        bh1 = int((base_wer / max_wer) * max_bar_h)
        draw_rounded_rect(draw, (bx1, base_y - bh1, bx1 + bar_w, base_y), 8 * scale, AMBER)
        t1 = f"{base_wer:.3f}%" if "Reprodução" in title else f"{base_wer:.2f}%"
        tw1 = draw.textlength(t1, font=f_val)
        draw.text((bx1 + (bar_w - tw1) / 2, base_y - bh1 - 26 * scale), t1, font=f_val, fill=AMBER)
        lbl1 = "Base"
        lw1 = draw.textlength(lbl1, font=f_small)
        draw.text((bx1 + (bar_w - lw1) / 2, base_y + 12 * scale), lbl1, font=f_small, fill=MUTED)

        bx2 = x0 + 306 * scale
        bh2 = int((ft_wer / max_wer) * max_bar_h)
        draw_rounded_rect(draw, (bx2, base_y - bh2, bx2 + bar_w, base_y), 8 * scale, accent)
        t2 = f"{ft_wer:.3f}%" if "Reprodução" in title else f"{ft_wer:.2f}%"
        tw2 = draw.textlength(t2, font=f_val)
        draw.text((bx2 + (bar_w - tw2) / 2, base_y - bh2 - 26 * scale), t2, font=f_val, fill=accent)
        lbl2 = "Fine-Tuned"
        lw2 = draw.textlength(lbl2, font=f_small)
        draw.text((bx2 + (bar_w - lw2) / 2, base_y + 12 * scale), lbl2, font=f_small, fill=MUTED)

        # Linha de base
        draw.line([(x0 + 40 * scale, base_y), (x0 + pw - 40 * scale, base_y)], fill=BORDER, width=2)

    draw.text(
        (48 * scale, 524 * scale),
        "Conclusão: a reprodução confirma a eficácia expressiva do fine-tuning no português espontâneo de São Paulo.",
        font=f_small,
        fill=MUTED,
    )

    img = img.resize((1200, 560), Image.Resampling.LANCZOS)
    img.save(out_path, format="PNG", optimize=True)


def generate_reproducibility_matrix(out_path: Path, data: dict) -> None:
    """Gráfico 3: Scorecard visual de reprodutibilidade científica."""
    scale = 2
    w, h = 1200 * scale, 580 * scale
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = load_font(28 * scale, bold=True)
    f_sub = load_font(15 * scale)
    f_label = load_font(16 * scale, bold=True)
    f_small = load_font(13 * scale)
    f_val = load_font(15 * scale, bold=True)

    scorecard = data["reproducibility_scorecard"]
    avg = sum(item["score"] for item in scorecard) / len(scorecard)

    draw.text((48 * scale, 32 * scale), "Scorecard de Reprodutibilidade Científica", font=f_title, fill=TEXT)
    draw.text(
        (48 * scale, 70 * scale),
        f"Diagnóstico por dimensão do estudo Lima et al. (2024) — Índice Geral: {avg:.1f} / 100",
        font=f_sub,
        fill=MUTED,
    )

    card_box = (36 * scale, 112 * scale, 1164 * scale, 535 * scale)
    draw_rounded_rect(draw, card_box, 14 * scale, CARD, BORDER, 2)

    bar_left = 365 * scale
    bar_max_w = 640 * scale
    row_top = 136 * scale
    row_step = 76 * scale

    for idx, item in enumerate(scorecard):
        y = row_top + idx * row_step
        score = int(item["score"])
        color = GREEN if score >= 85 else (AMBER if score >= 50 else RED)

        draw.text((58 * scale, y), item["dimension"], font=f_label, fill=TEXT)
        draw.text((58 * scale, y + 26 * scale), item["detail"], font=f_small, fill=MUTED)

        # Trilha e barra preenchida
        track_box = (bar_left, y + 4 * scale, bar_left + bar_max_w, y + 24 * scale)
        draw_rounded_rect(draw, track_box, 6 * scale, GRID)
        fill_w = max(12 * scale, int((score / 100.0) * bar_max_w))
        draw_rounded_rect(draw, (bar_left, y + 4 * scale, bar_left + fill_w, y + 24 * scale), 6 * scale, color)

        draw.text(
            (bar_left + bar_max_w + 18 * scale, y + 2 * scale),
            f"{score:>3}/100 ({item['status']})",
            font=f_val,
            fill=color,
        )

    draw.text(
        (48 * scale, 548 * scale),
        "Gargalos críticos: indisponibilidade dos pesos Wav2Vec2 no HF Hub e exigência de GPU A100 80GB para re-treino.",
        font=f_small,
        fill=MUTED,
    )

    img = img.resize((1200, 580), Image.Resampling.LANCZOS)
    img.save(out_path, format="PNG", optimize=True)


def _render_terminal_frame(lines: Iterable[tuple[str, tuple[int, int, int]]], title: str) -> Image.Image:
    w, h = 960, 540
    img = Image.new("RGB", (w, h), (13, 17, 23))
    draw = ImageDraw.Draw(img)

    # Janela de terminal
    draw_rounded_rect(draw, (14, 14, w - 14, h - 14), 12, (22, 27, 34), BORDER, 1)
    # Barra superior
    draw_rounded_rect(draw, (14, 14, w - 14, 48), 12, (30, 36, 44))
    draw.rectangle((14, 36, w - 14, 48), fill=(30, 36, 44))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse((32 + i * 20, 25, 44 + i * 20, 37), fill=c)

    f_hdr = load_font(13, bold=True)
    f_mono = load_font(13, mono=True)
    tw = draw.textlength(title, font=f_hdr)
    draw.text(((w - tw) / 2, 23), title, font=f_hdr, fill=MUTED)

    y = 62
    for text, color in lines:
        draw.text((28, y), text[:106], font=f_mono, fill=color)
        y += 18
        if y > h - 30:
            break
    return img


def generate_cli_demo_gif(out_path: Path, data: dict) -> None:
    """GIF curto demonstrando a execução real da CLI (`report` e `analyze`)."""
    report_lines = format_benchmark_report(data).splitlines()
    sample_records = load_predictions_jsonl(REPO_ROOT / "examples" / "sample_predictions.jsonl")
    analysis_lines = format_error_analysis(analyze_predictions(sample_records, top_k=3)).splitlines()

    frames: list[Image.Image] = []
    durations: list[int] = []

    # Cena 1: digitando `python -m nurc_asr report`
    cmd1 = "$ python -m nurc_asr report"
    for cut in (8, 18, len(cmd1)):
        frames.append(_render_terminal_frame([(cmd1[:cut] + "_", CYAN)], "nurc-asr CLI — Auditoria de Reprodutibilidade"))
        durations.append(180)

    # Cena 2: revelando a saída real do `report`
    colored_report: list[tuple[str, tuple[int, int, int]]] = [(cmd1, CYAN), ("", TEXT)]
    for ln in report_lines:
        if "VALIDADO" in ln or "Reprodução :" in ln:
            col = GREEN
        elif "DISCREPÂNCIA" in ln:
            col = AMBER
        elif "INDISPONÍVEL" in ln:
            col = RED
        elif ln.startswith("===") or "AUDITORIA" in ln or "IMPACTO" in ln or "SCORECARD" in ln:
            col = BLUE
        else:
            col = TEXT
        colored_report.append((ln, col))

    for step in (6, 13, len(colored_report)):
        frames.append(_render_terminal_frame(colored_report[:step], "nurc-asr CLI — Auditoria de Reprodutibilidade"))
        durations.append(350 if step < len(colored_report) else 2200)

    # Cena 3: digitando `python -m nurc_asr analyze examples/sample_predictions.jsonl`
    cmd2 = "$ python -m nurc_asr analyze examples/sample_predictions.jsonl"
    for cut in (16, 36, len(cmd2)):
        frames.append(_render_terminal_frame([(cmd2[:cut] + "_", CYAN)], "nurc-asr CLI — Análise de Erros PT-BR"))
        durations.append(180)

    colored_analysis: list[tuple[str, tuple[int, int, int]]] = [(cmd2, CYAN), ("", TEXT)]
    for ln in analysis_lines:
        if "Sensibilidade" in ln or "spontaneous_ptbr" in ln:
            col = GREEN
        elif "standard_ptbr" in ln:
            col = BLUE
        elif "raw" in ln and "%" in ln:
            col = AMBER
        elif ln.startswith("===") or "ANÁLISE DE ERROS" in ln or "Top " in ln:
            col = PURPLE
        else:
            col = TEXT
        colored_analysis.append((ln, col))

    for step in (7, 13, len(colored_analysis)):
        frames.append(_render_terminal_frame(colored_analysis[:step], "nurc-asr CLI — Análise de Erros PT-BR"))
        durations.append(350 if step < len(colored_analysis) else 2400)

    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    out_dir = REPO_ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data()

    targets = [
        (out_dir / "wer_comparison.png", generate_wer_comparison),
        (out_dir / "finetuning_impact.png", generate_finetuning_impact),
        (out_dir / "reproducibility_matrix.png", generate_reproducibility_matrix),
        (out_dir / "cli_demo.gif", generate_cli_demo_gif),
    ]
    for path, fn in targets:
        fn(path, data)
        print(f"Gerado: {path.relative_to(REPO_ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
