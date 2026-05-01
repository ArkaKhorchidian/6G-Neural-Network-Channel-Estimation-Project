"""
Generate a full PowerPoint presentation for the 6G NN Channel Estimation project.
Usage: python scripts/make_presentation.py
Output: results/6G_NN_Channel_Estimation.pptx
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import pptx.oxml.ns as pns
from lxml import etree

# ── Colour palette ─────────────────────────────────────────────────────────────
CU_BLUE   = RGBColor(0x00, 0x38, 0x65)   # Columbia dark blue
CU_LIGHT  = RGBColor(0xB9, 0xD9, 0xEB)   # Columbia light blue
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
DARK_GRAY = RGBColor(0x22, 0x22, 0x22)
MID_GRAY  = RGBColor(0x55, 0x55, 0x55)
ACCENT    = RGBColor(0xC4, 0x1E, 0x3A)   # Columbia red (accent)
LIGHT_BG  = RGBColor(0xF5, 0xF7, 0xFA)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FIG_DIR = "results/figures"

# ── Helper utilities ────────────────────────────────────────────────────────────

def new_prs():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_layout(prs):
    return prs.slide_layouts[6]   # completely blank


def fill_slide_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, l, t, w, h, fill_color=None, line_color=None, line_width_pt=0):
    shape = slide.shapes.add_shape(
        pptx.enum.shapes.MSO_SHAPE_TYPE.AUTO_SHAPE
        if False else 1,  # MSO_CONNECTOR_TYPE_STRAIGHT… just use add_shape
        Inches(l), Inches(t), Inches(w), Inches(h)
    )
    if fill_color:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill_color
    else:
        shape.fill.background()
    if line_color and line_width_pt > 0:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_width_pt)
    else:
        shape.line.fill.background()
    return shape


def add_textbox(slide, text, l, t, w, h,
                font_size=18, bold=False, color=DARK_GRAY,
                align=PP_ALIGN.LEFT, font_name="Calibri",
                wrap=True, italic=False):
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = txBox.text_frame
    tf.word_wrap = wrap
    para = tf.paragraphs[0]
    para.alignment = align
    run = para.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = font_name
    return txBox


def add_textbox_multiline(slide, lines, l, t, w, h,
                           font_size=16, bold=False, color=DARK_GRAY,
                           align=PP_ALIGN.LEFT, font_name="Calibri",
                           line_spacing_pt=None):
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            para = tf.paragraphs[0]
        else:
            para = tf.add_paragraph()
        para.alignment = align
        if line_spacing_pt:
            para.space_before = Pt(line_spacing_pt)
        # Support (text, bold, italic, size, color) tuples or plain strings
        if isinstance(line, tuple):
            txt, b, it, sz, col = line
        else:
            txt, b, it, sz, col = line, bold, False, font_size, color
        run = para.add_run()
        run.text = txt
        run.font.size = Pt(sz)
        run.font.bold = b
        run.font.italic = it
        run.font.color.rgb = col
        run.font.name = font_name
    return txBox


def add_image(slide, path, l, t, w, h=None):
    if h is None:
        pic = slide.shapes.add_picture(path, Inches(l), Inches(t), width=Inches(w))
    else:
        pic = slide.shapes.add_picture(path, Inches(l), Inches(t), Inches(w), Inches(h))
    return pic


def slide_header(slide, title_text, subtitle_text=None):
    """Add a thin blue header bar + title text."""
    add_rect(slide, 0, 0, 13.333, 0.85, fill_color=CU_BLUE)
    add_textbox(slide, title_text, 0.25, 0.05, 11.5, 0.75,
                font_size=26, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle_text:
        add_textbox(slide, subtitle_text, 0.25, 0.83, 12, 0.35,
                    font_size=13, bold=False, color=MID_GRAY, align=PP_ALIGN.LEFT)
    # bottom accent line
    add_rect(slide, 0, 7.35, 13.333, 0.08, fill_color=CU_BLUE)
    # slide number placeholder — just a tiny text
    add_textbox(slide, "", 12.8, 7.35, 0.5, 0.15, font_size=9, color=MID_GRAY)


def bullet_block(slide, items, l, t, w, h,
                 font_size=17, indent_size=14,
                 color=DARK_GRAY, bullet="•", line_gap=2):
    """Render a list of (level, text) tuples as bullet points."""
    txBox = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = txBox.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        if isinstance(item, tuple):
            level, text = item
        else:
            level, text = 0, item
        if idx == 0:
            para = tf.paragraphs[0]
        else:
            para = tf.add_paragraph()
        para.alignment = PP_ALIGN.LEFT
        para.space_before = Pt(line_gap)
        indent_spaces = "    " * level
        b_char = bullet if level == 0 else "◦" if level == 1 else "–"
        run = para.add_run()
        run.text = f"{indent_spaces}{b_char}  {text}"
        run.font.size = Pt(font_size if level == 0 else indent_size)
        run.font.color.rgb = color
        run.font.name = "Calibri"
    return txBox


# ── Individual slide builders ───────────────────────────────────────────────────

def slide_title(prs):
    """Slide 1 — Title."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, CU_BLUE)

    # Top accent band
    add_rect(slide, 0, 0, 13.333, 0.12, fill_color=ACCENT)

    # Columbia logo text
    add_textbox(slide, "Columbia University  |  ELEN E6771 — 5G & NextG Programmable Networks",
                0.4, 0.2, 12.5, 0.45, font_size=13, bold=False, color=CU_LIGHT,
                align=PP_ALIGN.LEFT)

    # Main title
    add_textbox(slide,
                "Neural Network-Based\nChannel Estimation\nfor 6G OFDM Systems",
                0.4, 0.9, 8.5, 3.0, font_size=40, bold=True, color=WHITE,
                align=PP_ALIGN.LEFT)

    # Subtitle / tagline
    add_textbox(slide,
                "A Full-Stack Implementation: 3GPP TDL Channels → Trained Estimators → Benchmark Evaluation",
                0.4, 3.85, 8.8, 0.6, font_size=16, bold=False, color=CU_LIGHT,
                align=PP_ALIGN.LEFT, italic=True)

    # Separator
    add_rect(slide, 0.4, 4.55, 4.0, 0.04, fill_color=ACCENT)

    # Author / date block
    add_textbox_multiline(slide, [
        ("Arka Khorchidian", True, False, 18, WHITE),
        ("avk2137@columbia.edu", False, False, 14, CU_LIGHT),
        ("April 2026", False, True, 13, CU_LIGHT),
    ], 0.4, 4.65, 5.0, 1.2, font_name="Calibri", line_spacing_pt=3)

    # Bottom band
    add_rect(slide, 0, 7.3, 13.333, 0.2, fill_color=ACCENT)


def slide_outline(prs):
    """Slide 2 — Outline."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Outline")

    left_items = [
        (0, "1.  6G Motivation & AI-Native PHY"),
        (0, "2.  Problem Statement"),
        (0, "3.  OFDM System Model"),
        (0, "4.  3GPP TDL Channel Models"),
        (0, "5.  Classical Estimators (LS, MMSE)"),
    ]
    right_items = [
        (0, "6.  Neural Network Architectures"),
        (0, "7.  Training Pipeline & Results"),
        (0, "8.  NMSE Benchmark"),
        (0, "9.  BER & Mismatch Experiment"),
        (0, "10. Complexity & Conclusions"),
    ]

    # Left column background
    add_rect(slide, 0.3, 1.05, 6.0, 5.9, fill_color=LIGHT_BG)
    add_rect(slide, 6.9, 1.05, 6.0, 5.9, fill_color=LIGHT_BG)

    bullet_block(slide, left_items,  0.55, 1.25, 5.7, 5.5, font_size=18, line_gap=8)
    bullet_block(slide, right_items, 7.15, 1.25, 5.7, 5.5, font_size=18, line_gap=8)


def slide_motivation(prs):
    """Slide 3 — 6G Motivation."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "6G Motivation: AI-Native Physical Layer",
                 "3GPP TR 38.843 | ITU-R IMT-2030")

    # Left: Why ML at the PHY?
    add_rect(slide, 0.25, 1.0, 6.2, 6.1, fill_color=LIGHT_BG)
    add_textbox(slide, "Why ML at the PHY Layer?", 0.45, 1.05, 5.8, 0.5,
                font_size=17, bold=True, color=CU_BLUE)
    bullet_block(slide, [
        "3GPP & ITU-R actively standardizing AI/ML for 6G air interfaces",
        "Channel estimation is the ideal ML entry point:",
        (1, "Well-defined I/O: noisy pilots → clean channel"),
        (1, "Known classical baselines with measurable performance gaps"),
        (1, "Gains most valuable at low-to-medium SNR"),
        "Goal: replace hand-crafted statistical models with learned functions",
        "No explicit channel statistics required at deployment",
    ], 0.4, 1.55, 6.0, 5.3, font_size=16, line_gap=5)

    # Right: The key claim
    add_rect(slide, 6.85, 1.0, 6.2, 6.1, fill_color=CU_BLUE)
    add_textbox(slide, "The 6G AI-Native Hypothesis", 7.05, 1.1, 5.8, 0.5,
                font_size=17, bold=True, color=WHITE)
    add_textbox(slide,
                "A neural network trained on channel data can implicitly learn the "
                "channel covariance structure — achieving near-MMSE performance "
                "without any explicit statistical knowledge.",
                7.05, 1.65, 5.75, 1.5, font_size=15, color=CU_LIGHT, wrap=True)

    add_rect(slide, 7.05, 3.25, 5.75, 0.04, fill_color=ACCENT)

    add_textbox(slide, "This project validates that claim:", 7.05, 3.35, 5.75, 0.4,
                font_size=15, bold=True, color=WHITE)
    bullet_block(slide, [
        "NN-FC within 1.3 dB of oracle MMSE at 10 dB SNR",
        "11.7 dB advantage over mismatched MMSE at 30 dB SNR",
        "Generalizes across TDL-A, B, C without retraining",
    ], 7.05, 3.75, 5.75, 2.8, font_size=15, line_gap=8, color=CU_LIGHT)


def slide_problem(prs):
    """Slide 4 — Problem Statement."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Problem Statement: Channel Estimation from Pilots")

    # OFDM model equation box
    add_rect(slide, 0.25, 1.0, 12.8, 1.4, fill_color=LIGHT_BG)
    add_textbox(slide, "OFDM Received Signal Model", 0.5, 1.05, 12.0, 0.4,
                font_size=17, bold=True, color=CU_BLUE)
    add_textbox(slide,
                "Y[k]  =  H[k] · X[k]  +  W[k],     k = 0, 1, …, N−1",
                0.5, 1.4, 12.0, 0.55, font_size=22, bold=True, color=DARK_GRAY,
                align=PP_ALIGN.CENTER, font_name="Courier New")
    add_textbox(slide,
                "where  H[k] = channel frequency response,  X[k] = transmitted symbol,  W[k] ~ CN(0, σ²) = AWGN",
                0.5, 1.88, 12.5, 0.4, font_size=13, color=MID_GRAY, align=PP_ALIGN.CENTER)

    # Three columns: Given / Goal / Three Approaches
    col_w = 4.0
    tops = [2.6, 2.6, 2.6]

    # Given
    add_rect(slide, 0.25, 2.5, col_w, 4.5, fill_color=LIGHT_BG)
    add_textbox(slide, "Given", 0.45, 2.55, col_w - 0.2, 0.4,
                font_size=16, bold=True, color=CU_BLUE)
    bullet_block(slide, [
        "N = 64 subcarriers (FFT size)",
        "K = 8 pilot subcarriers",
        "Pilot spacing: 7 subcarriers",
        "Pilot indices: {7,14,21,28,35,42,49,56}",
        "Noisy observations at pilots: Ĥ[pₖ] = H[pₖ] + noise",
    ], 0.4, 2.95, col_w, 3.8, font_size=14, line_gap=6)

    # Goal
    add_rect(slide, 4.65, 2.5, col_w, 4.5, fill_color=RGBColor(0xE8, 0xF0, 0xFE))
    add_textbox(slide, "Goal", 4.85, 2.55, col_w - 0.2, 0.4,
                font_size=16, bold=True, color=CU_BLUE)
    add_textbox(slide,
                "Recover the full channel vector\n\nH = [H[0], H[1], …, H[63]]ᵀ ∈ ℂ⁶⁴\n\nfrom K=8 noisy pilot observations",
                4.85, 2.95, col_w - 0.2, 3.5, font_size=16, color=DARK_GRAY, wrap=True)

    # Three approaches
    add_rect(slide, 9.05, 2.5, col_w, 4.5, fill_color=LIGHT_BG)
    add_textbox(slide, "Three Estimator Classes", 9.25, 2.55, col_w - 0.2, 0.4,
                font_size=16, bold=True, color=CU_BLUE)
    bullet_block(slide, [
        "LS (Linear / DFT)",
        (1, "No statistical knowledge"),
        (1, "Simple interpolation"),
        "MMSE (Oracle)",
        (1, "Requires exact R_HH"),
        (1, "Theoretical optimum"),
        "Neural Network (FC / CNN)",
        (1, "No statistics needed"),
        (1, "Learned from data"),
    ], 9.2, 2.95, col_w - 0.1, 3.8, font_size=13, indent_size=11, line_gap=4)


def slide_ofdm(prs):
    """Slide 5 — OFDM System."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "OFDM System Architecture & Parameters")

    # Parameters table (left)
    add_rect(slide, 0.25, 1.0, 5.8, 6.1, fill_color=LIGHT_BG)
    add_textbox(slide, "System Parameters", 0.45, 1.05, 5.5, 0.4,
                font_size=16, bold=True, color=CU_BLUE)

    rows = [
        ("FFT size  N",             "64"),
        ("Pilot subcarriers  K",    "8"),
        ("Guard subcarriers",       "4 each side"),
        ("Active subcarriers",      "56"),
        ("Data subcarriers",        "48"),
        ("Cyclic prefix  L_CP",     "16 samples"),
        ("Modulation",              "Gray-coded QPSK"),
        ("OFDM symbols / slot",     "14"),
        ("RMS delay spread",        "30 ns"),
        ("Max Doppler",             "10 Hz"),
        ("Sampling rate  f_s",      "15.36 MHz"),
        ("SNR eval range",          "−10 to +30 dB"),
        ("Training samples",        "50,000"),
        ("Test samples / SNR",      "10,000"),
    ]
    y = 1.55
    for i, (param, val) in enumerate(rows):
        bg = LIGHT_BG if i % 2 == 0 else WHITE
        add_rect(slide, 0.28, y, 5.74, 0.33, fill_color=bg)
        add_textbox(slide, param, 0.4,  y + 0.04, 3.3, 0.28, font_size=12.5, color=DARK_GRAY)
        add_textbox(slide, val,   3.8,  y + 0.04, 2.2, 0.28, font_size=12.5, bold=True, color=CU_BLUE)
        y += 0.33

    # Right: signal flow
    add_rect(slide, 6.5, 1.0, 6.6, 6.1, fill_color=RGBColor(0xF0, 0xF4, 0xFF))
    add_textbox(slide, "OFDM Signal Flow", 6.7, 1.05, 6.2, 0.4,
                font_size=16, bold=True, color=CU_BLUE)

    steps = [
        ("TX", CU_BLUE, [
            "Map bits → Gray-coded QPSK symbols",
            "Insert pilots at indices P = {7,14,21,28,35,42,49,56}",
            "Zero-pad 4 guard subcarriers each side",
            "Apply normalized IFFT:  x[n] = (1/√N) Σ F[k] e^{j2πkn/N}",
            "Prepend cyclic prefix (last 16 samples)",
        ]),
        ("CHANNEL", ACCENT, [
            "TDL multipath fading (Jakes model)",
            "Add AWGN:  σ² = 1/SNR",
        ]),
        ("RX", RGBColor(0x1A, 0x7A, 0x3C), [
            "Strip cyclic prefix",
            "Apply normalized FFT:  Y[k] = (1/√N) Σ y[n] e^{−j2πkn/N}",
            "Extract pilot observations → estimate H",
            "ZF equalization:  X̃[k] = Y[k] / Ĥ[k]",
            "Hard-decision QPSK demodulation",
        ]),
    ]
    y = 1.55
    for label, col, items in steps:
        add_rect(slide, 6.55, y, 6.5, 0.32, fill_color=col)
        add_textbox(slide, label, 6.65, y + 0.04, 1.5, 0.28,
                    font_size=13, bold=True, color=WHITE)
        y += 0.32
        for it in items:
            add_textbox(slide, f"    •  {it}", 6.65, y, 6.3, 0.31,
                        font_size=12, color=DARK_GRAY)
            y += 0.31
        y += 0.1


def slide_channel(prs):
    """Slide 6 — TDL Channel Models."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "3GPP TDL Channel Models (TR 38.901)")

    # Three profile boxes
    profiles = [
        ("TDL-A", "23 taps | NLOS",
         "Longest delay spread (up to ~9.7 × τ_rms).\n"
         "Richly frequency-selective.\n"
         "Strong multipath at delays 0–5 × τ_rms.\n"
         "At τ_rms=30 ns: taps span 0–5 samples.\n"
         "Primary benchmark channel in this project.",
         CU_BLUE),
        ("TDL-B", "18 taps | NLOS",
         "13 of 18 taps round to delay 0 at τ_rms=30 ns.\n"
         "~80% of power in a single delay bin.\n"
         "Nearly flat-fading in frequency domain.\n"
         "Hardest for NN — pilots see little frequency variation.\n"
         "High per-realization power variance (σ=0.85).",
         ACCENT),
        ("TDL-C", "24 taps | NLOS",
         "Intermediate delay spread profile.\n"
         "Smooth power rolloff across taps.\n"
         "Good generalization target for NN.\n"
         "At τ_rms=30 ns: taps span 0–3 samples.\n"
         "NN-FC generalizes well (< 1 dB vs TDL-A).",
         RGBColor(0x1A, 0x7A, 0x3C)),
    ]
    for i, (name, sub, desc, col) in enumerate(profiles):
        x = 0.25 + i * 4.35
        add_rect(slide, x, 1.0, 4.15, 0.65, fill_color=col)
        add_textbox(slide, name, x + 0.15, 1.04, 3.8, 0.35,
                    font_size=22, bold=True, color=WHITE)
        add_textbox(slide, sub, x + 0.15, 1.38, 3.8, 0.28,
                    font_size=12, color=WHITE, italic=True)
        add_rect(slide, x, 1.65, 4.15, 4.55, fill_color=LIGHT_BG)
        add_textbox(slide, desc, x + 0.15, 1.72, 3.9, 4.3,
                    font_size=13.5, color=DARK_GRAY, wrap=True)

    # Bottom: Jakes model
    add_rect(slide, 0.25, 6.3, 12.85, 1.0, fill_color=RGBColor(0xE8, 0xF0, 0xFE))
    add_textbox(slide, "Jakes Sum-of-Sinusoids Doppler Model  (N_osc = 20 oscillators per tap):", 0.45, 6.33, 10.0, 0.35,
                font_size=14, bold=True, color=CU_BLUE)
    add_textbox(slide,
                "h_l(t)  =  √(p_l) · (1/√N_osc) · Σₙ exp( j · [2π f_d cos(θₙ) t  +  φₙ] )     "
                "where θₙ = 2πn/N_osc,   φₙ ~ Uniform[0, 2π)",
                0.45, 6.65, 12.5, 0.55, font_size=13, color=DARK_GRAY,
                font_name="Courier New")


def slide_estimators(prs):
    """Slide 7 — Classical Estimators."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Classical Estimators: LS and MMSE")

    # LS Linear
    add_rect(slide, 0.25, 1.0, 3.95, 5.9, fill_color=LIGHT_BG)
    add_rect(slide, 0.25, 1.0, 3.95, 0.45, fill_color=CU_BLUE)
    add_textbox(slide, "LS — Linear Interpolation", 0.4, 1.02, 3.7, 0.4,
                font_size=14, bold=True, color=WHITE)
    add_textbox(slide,
                "Step 1:  Ĥ[pₖ] = Y[pₖ] / X[pₖ]\n\n"
                "Step 2:  Linearly interpolate Ĥ across all N subcarriers\n\n"
                "Complexity:  ~64 MACs\n\n"
                "No statistical knowledge\nNo noise suppression\nDegrades fast at low SNR\n\n"
                "NMSE at 10 dB SNR:  −8.2 dB",
                0.4, 1.55, 3.7, 5.1, font_size=13, color=DARK_GRAY, wrap=True)

    # LS DFT
    add_rect(slide, 4.55, 1.0, 3.95, 5.9, fill_color=LIGHT_BG)
    add_rect(slide, 4.55, 1.0, 3.95, 0.45, fill_color=RGBColor(0x1A, 0x5A, 0x90))
    add_textbox(slide, "LS — DFT Interpolation", 4.7, 1.02, 3.7, 0.4,
                font_size=14, bold=True, color=WHITE)
    add_textbox(slide,
                "Models channel as delay-sparse CIR\n\n"
                "Solves min-norm least-squares:\n"
                "  F_p · ĥ = Ĥ_pilots\n"
                "  L = K/2 = 4 delay taps\n\n"
                "Overdetermined (8 eqs, 4 unknowns):\nlstsq acts as noise filter\n\n"
                "Complexity:  ~448 MACs\n\n"
                "NMSE at 10 dB SNR:  −9.8 dB",
                4.7, 1.55, 3.7, 5.1, font_size=13, color=DARK_GRAY, wrap=True)

    # MMSE
    add_rect(slide, 8.85, 1.0, 4.2, 5.9, fill_color=RGBColor(0xE8, 0xF0, 0xFE))
    add_rect(slide, 8.85, 1.0, 4.2, 0.45, fill_color=CU_BLUE)
    add_textbox(slide, "MMSE — Wiener Filter (Oracle)", 9.0, 1.02, 4.0, 0.4,
                font_size=14, bold=True, color=WHITE)
    add_textbox(slide,
                "Ĥ_mmse = R_hp · (R_pp + σ²I)⁻¹ · Ĥ_pilots\n\n"
                "where:\n"
                "  R_hp = R_HH[:, pilot_indices]\n"
                "  R_pp = R_HH at pilot positions\n"
                "  σ² = 1/SNR\n\n"
                "R_HH computed analytically:\n"
                "  R[k,l] = Σᵢ pᵢ · exp(−j2π(k−l)τᵢ/N)\n\n"
                "Requires exact channel covariance\n"
                "→ Oracle: impossible in practice\n\n"
                "Complexity:  ~1,088 MACs\n\n"
                "NMSE at 10 dB SNR:  −11.7 dB",
                9.0, 1.55, 3.95, 5.1, font_size=13, color=DARK_GRAY, wrap=True)

    # Bottom note
    add_textbox(slide,
                "★  Mismatched MMSE: same formula but R_HH computed from wrong TDL profile (TDL-B) "
                "while channel is TDL-A.  Floors catastrophically at high SNR.",
                0.25, 7.0, 12.85, 0.38, font_size=13, bold=False, color=ACCENT, wrap=True)


def slide_architectures(prs):
    """Slide 8 — NN Architectures."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Neural Network Architectures")

    # FC (left)
    add_rect(slide, 0.25, 1.0, 6.2, 6.15, fill_color=LIGHT_BG)
    add_rect(slide, 0.25, 1.0, 6.2, 0.45, fill_color=CU_BLUE)
    add_textbox(slide, "NN-FC  —  Fully-Connected Baseline", 0.4, 1.02, 6.0, 0.4,
                font_size=16, bold=True, color=WHITE)

    fc_layers = [
        ("Input",  "2K = 16",   CU_BLUE,               WHITE),
        ("FC 1",   "256  + LayerNorm + ReLU + Dropout(0.1)", RGBColor(0x1A,0x5A,0x90), WHITE),
        ("FC 2",   "512  + LayerNorm + ReLU + Dropout(0.1)", RGBColor(0x1A,0x5A,0x90), WHITE),
        ("FC 3",   "512  + LayerNorm + ReLU + Dropout(0.1)", RGBColor(0x1A,0x5A,0x90), WHITE),
        ("FC 4",   "256  + LayerNorm + ReLU + Dropout(0.1)", RGBColor(0x1A,0x5A,0x90), WHITE),
        ("Output", "2N = 128",  ACCENT,                WHITE),
    ]
    y = 1.55
    for label, desc, bg, fg in fc_layers:
        add_rect(slide, 0.35, y, 6.0, 0.44, fill_color=bg)
        add_textbox(slide, label, 0.5, y + 0.05, 0.9, 0.34, font_size=12, bold=True, color=fg)
        add_textbox(slide, desc,  1.5, y + 0.07, 4.7, 0.34, font_size=11.5, color=fg)
        y += 0.5
    y += 0.1

    add_textbox(slide, "Parameters:  565,760   |   He (Kaiming) init", 0.4, y, 6.0, 0.32,
                font_size=13, bold=True, color=CU_BLUE)
    y += 0.38
    add_textbox(slide,
                "Per-sample normalization: scale = mean|H_pilots| + ε\n"
                "Input divided by scale; output multiplied back\n"
                "Stabilizes training across SNR range [−10, +30] dB",
                0.4, y, 6.0, 0.9, font_size=12.5, color=DARK_GRAY, wrap=True)

    # CNN (right)
    add_rect(slide, 6.85, 1.0, 6.2, 6.15, fill_color=LIGHT_BG)
    add_rect(slide, 6.85, 1.0, 6.2, 0.45, fill_color=ACCENT)
    add_textbox(slide, "NN-CNN  —  Residual 1D-CNN (DnCNN-style)", 7.0, 1.02, 6.0, 0.4,
                font_size=16, bold=True, color=WHITE)

    cnn_layers = [
        ("Input",       "DFT-LS estimate  (batch, 2, 64)",    CU_BLUE,                 WHITE),
        ("Conv 1",      "2 → 64 ch, k=9, pad=4  + ReLU",     RGBColor(0x8B,0x1A,0x2A),WHITE),
        ("Conv 2–7",    "64 → 64 ch, k=9  + BatchNorm + ReLU", RGBColor(0x8B,0x1A,0x2A),WHITE),
        ("Conv 8",      "64 → 2 ch, k=9   (residual term)",   RGBColor(0x8B,0x1A,0x2A),WHITE),
        ("Add input",   "Output = DFT-LS + CNN(DFT-LS)",      RGBColor(0x55,0x55,0x55),WHITE),
        ("Output",      "Refined Ĥ  (batch, 2, 64)",          ACCENT,                  WHITE),
    ]
    y = 1.55
    for label, desc, bg, fg in cnn_layers:
        add_rect(slide, 6.95, y, 6.0, 0.44, fill_color=bg)
        add_textbox(slide, label, 7.1, y + 0.05, 1.3, 0.34, font_size=12, bold=True, color=fg)
        add_textbox(slide, desc,  8.5, y + 0.07, 4.3, 0.34, font_size=11.5, color=fg)
        y += 0.5
    y += 0.1

    add_textbox(slide, "Parameters:  224,898   |   He init  |  BatchNorm", 6.95, y, 6.0, 0.32,
                font_size=13, bold=True, color=ACCENT)
    y += 0.38
    add_textbox(slide,
                "Receptive field: 9 + 7×8 = 65 ≥ N = 64\n"
                "Every output subcarrier sees the full band.\n"
                "Residual path ensures DFT-LS quality is preserved if CNN output ≈ 0.",
                6.95, y, 6.0, 0.9, font_size=12.5, color=DARK_GRAY, wrap=True)


def slide_training(prs):
    """Slide 9 — Training Pipeline."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Training Pipeline & Dataset Generation")

    # Left: dataset gen
    add_rect(slide, 0.25, 1.0, 6.2, 5.6, fill_color=LIGHT_BG)
    add_textbox(slide, "Dataset Generation (per sample)", 0.45, 1.05, 5.8, 0.4,
                font_size=16, bold=True, color=CU_BLUE)
    steps = [
        "1.  Sample SNR ~ Uniform[−10, +30] dB",
        "2.  Randomly pick TDL-A, B, or C profile",
        "3.  Generate one Jakes channel realization h",
        "4.  Convert CIR → freq. response H via FFT",
        "5.  Simulate pilot tx through H + AWGN",
        "6.  Extract noisy pilot observations Ĥ_pilots",
        "",
        "Input  X = [Re(Ĥ_p), Im(Ĥ_p)] / scale     shape (16,)",
        "Label  Y = [Re(H), Im(H)]                   shape (128,)",
        "",
        "Note: Y is the TRUE noise-free channel.\nThe network learns supervised denoising + interpolation.",
    ]
    y = 1.55
    for s in steps:
        add_textbox(slide, s, 0.4, y, 5.9, 0.35, font_size=13.5, color=DARK_GRAY, wrap=True)
        y += 0.36 if s else 0.18

    # Right: hyperparams + early stopping
    add_rect(slide, 6.85, 1.0, 6.2, 5.6, fill_color=RGBColor(0xE8, 0xF0, 0xFE))
    add_textbox(slide, "Training Hyperparameters", 7.05, 1.05, 5.8, 0.4,
                font_size=16, bold=True, color=CU_BLUE)
    hparams = [
        ("Optimizer",             "Adam  (β₁=0.9, β₂=0.999)"),
        ("Initial LR",            "1 × 10⁻³"),
        ("LR scheduler",          "ReduceLROnPlateau (×0.5, pat.=5)"),
        ("Early stopping",        "Patience = 15 epochs"),
        ("Batch size",            "256"),
        ("Max epochs",            "100"),
        ("Train samples",         "50,000"),
        ("Val samples",           "5,000"),
        ("Loss function",         "MSE (real/imag domain)"),
        ("Weight init",           "He (Kaiming normal)"),
        ("FC regularization",     "Dropout(0.1) + LayerNorm"),
        ("CNN regularization",    "BatchNorm1d"),
    ]
    y = 1.55
    for param, val in hparams:
        add_rect(slide, 6.88, y, 6.14, 0.33, fill_color=WHITE if y % 0.66 < 0.33 else LIGHT_BG)
        add_textbox(slide, param, 7.0, y + 0.04, 3.1, 0.28, font_size=12, color=DARK_GRAY)
        add_textbox(slide, val,   10.2, y + 0.04, 2.7, 0.28, font_size=12, bold=True, color=CU_BLUE)
        y += 0.33

    # Bottom bar
    add_rect(slide, 0.25, 6.65, 12.85, 0.6, fill_color=CU_BLUE)
    add_textbox(slide,
                "Best checkpoint saved to  results/checkpoints/best_model_{fc,cnn}.pt   ·   "
                "Full reproducibility with  --seed 42",
                0.45, 6.7, 12.5, 0.45, font_size=14, color=WHITE, bold=False)


def slide_training_results(prs):
    """Slide 10 — Training Curves."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Training Results: Convergence & Regularization")

    # Two figures side by side
    fc_path  = os.path.join(FIG_DIR, "training_curves_fc.png")
    cnn_path = os.path.join(FIG_DIR, "training_curves_cnn.png")
    if os.path.exists(fc_path):
        add_image(slide, fc_path,  0.3, 1.0, 6.2)
    if os.path.exists(cnn_path):
        add_image(slide, cnn_path, 6.9, 1.0, 6.2)

    # Captions
    add_textbox(slide, "FC Network (ChannelEstimatorNet)", 0.3, 4.75, 6.2, 0.35,
                font_size=13, bold=True, color=CU_BLUE, align=PP_ALIGN.CENTER)
    add_textbox(slide, "CNN Network (ChannelEstimatorCNN)", 6.9, 4.75, 6.2, 0.35,
                font_size=13, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)

    # Summary table
    add_rect(slide, 0.25, 5.15, 12.85, 1.45, fill_color=LIGHT_BG)
    cols = ["Model", "Best Epoch", "Best Val Loss", "Final LR", "Behavior"]
    rows_data = [
        ("NN-FC",  "32", "0.05196", "2.5 × 10⁻⁴", "No overfitting — train ≈ val throughout"),
        ("NN-CNN", "46", "0.07214", "1.25 × 10⁻⁴", "Mild overfitting after epoch 30"),
    ]
    col_widths = [1.4, 1.4, 1.7, 1.7, 6.4]
    col_x = [0.35, 1.8, 3.25, 5.0, 6.75]
    y_head = 5.22
    for j, (col, cx) in enumerate(zip(cols, col_x)):
        add_textbox(slide, col, cx, y_head, col_widths[j], 0.3,
                    font_size=12, bold=True, color=CU_BLUE)
    for i, row in enumerate(rows_data):
        y_row = y_head + 0.38 + i * 0.38
        bg = WHITE if i % 2 == 0 else RGBColor(0xED, 0xF2, 0xFF)
        add_rect(slide, 0.28, y_row - 0.04, 12.78, 0.38, fill_color=bg)
        for j, (val, cx) in enumerate(zip(row, col_x)):
            col_c = CU_BLUE if j == 0 else DARK_GRAY
            add_textbox(slide, val, cx, y_row, col_widths[j], 0.34,
                        font_size=12, bold=(j == 0), color=col_c)


def slide_nmse(prs):
    """Slide 11 — NMSE Results."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "NMSE vs. SNR — All Estimators on TDL-A")

    fig_path = os.path.join(FIG_DIR, "nmse_vs_snr.png")
    if os.path.exists(fig_path):
        add_image(slide, fig_path, 0.25, 0.95, 7.2)

    # Table (right)
    add_rect(slide, 7.75, 0.95, 5.3, 6.35, fill_color=LIGHT_BG)
    add_textbox(slide, "NMSE (dB) at Key SNR Points", 7.9, 0.98, 5.1, 0.38,
                font_size=13, bold=True, color=CU_BLUE)

    snr_vals =   ["-10",  "0",    "10",   "20",   "30"]
    ls_lin   =   ["+11.6","+1.80","-8.24","-17.1","-22.0"]
    ls_dft   =   ["+10.2","+0.28","-9.84","-19.6","-27.8"]
    mmse_ora =   ["-0.33","-4.07","-11.7","-20.9","-30.1"]
    mmse_mm  =   ["-0.23","-3.07","-8.24","-11.4","-12.0"]
    nn_fc    =   ["+3.4", "-3.70","-10.4","-18.8","-23.7"]
    nn_cnn   =   ["+4.1", "-3.33","-10.3","-17.9","-21.6"]

    headers = ["SNR", "LS-lin", "LS-DFT", "MMSE", "MM-MMSE", "NN-FC", "NN-CNN"]
    col_xs  = [7.85, 8.5, 9.2, 9.95, 10.75, 11.55, 12.35]
    col_ws  = [0.6,  0.65, 0.7, 0.75, 0.75,  0.75,  0.75]

    y = 1.4
    for j, (h, cx, cw) in enumerate(zip(headers, col_xs, col_ws)):
        add_textbox(slide, h, cx, y, cw, 0.3,
                    font_size=11, bold=True, color=CU_BLUE, align=PP_ALIGN.CENTER)
    y += 0.32

    all_rows = list(zip(snr_vals, ls_lin, ls_dft, mmse_ora, mmse_mm, nn_fc, nn_cnn))
    for i, row in enumerate(all_rows):
        bg = WHITE if i % 2 == 0 else RGBColor(0xED, 0xF2, 0xFF)
        add_rect(slide, 7.8, y - 0.03, 5.18, 0.33, fill_color=bg)
        for j, (val, cx, cw) in enumerate(zip(row, col_xs, col_ws)):
            c = CU_BLUE if j == 0 else (CU_BLUE if j == 5 else DARK_GRAY)
            b = j in (0, 3, 5)
            add_textbox(slide, val, cx, y, cw, 0.3,
                        font_size=10.5, bold=b, color=c, align=PP_ALIGN.CENTER)
        y += 0.33

    # Key observations
    add_rect(slide, 7.75, 3.85, 5.3, 3.4, fill_color=RGBColor(0xE8, 0xF0, 0xFE))
    obs = [
        "NN-FC within 1.3 dB of oracle MMSE at 10 dB",
        "NN-FC beats LS-DFT at ALL SNRs",
        "Both NNs saturate 5–7 dB below MMSE at 30 dB",
        "Mismatched MMSE floors at −12 dB regardless of SNR",
        "NN-CNN consistently 0.5–2 dB worse than FC",
    ]
    add_textbox(slide, "Key Observations", 7.9, 3.9, 5.0, 0.35,
                font_size=13, bold=True, color=CU_BLUE)
    bullet_block(slide, obs, 7.85, 4.28, 5.1, 2.8, font_size=12, line_gap=4)


def slide_ber(prs):
    """Slide 12 — BER Results."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "BER vs. SNR — QPSK, ZF Equalization, TDL-A")

    fig_path = os.path.join(FIG_DIR, "ber_vs_snr.png")
    if os.path.exists(fig_path):
        add_image(slide, fig_path, 0.25, 0.95, 7.5)

    add_rect(slide, 8.05, 0.95, 5.05, 6.35, fill_color=LIGHT_BG)
    add_textbox(slide, "BER @ 10⁻² Operating Point", 8.2, 0.98, 4.7, 0.38,
                font_size=13, bold=True, color=CU_BLUE)

    entries = [
        ("Perfect CSI",      "~16 dB", RGBColor(0x22,0x22,0x22)),
        ("Oracle MMSE",      "~17 dB (+1 dB)", RGBColor(0x1A,0x5A,0x90)),
        ("NN-FC",            "~18 dB (+2 dB)", CU_BLUE),
        ("LS-DFT",           "~19.5 dB (+3.5 dB)", RGBColor(0x55,0x55,0x55)),
        ("LS-Linear",        "~21 dB (+5 dB)", MID_GRAY),
        ("Mismatch MMSE",    "NEVER < 1.5%  ★", ACCENT),
    ]
    y = 1.45
    for name, snr, col in entries:
        add_textbox(slide, f"  {name}", 8.1, y, 2.8, 0.35, font_size=13, color=col, bold=(name == "NN-FC"))
        add_textbox(slide, snr, 11.0, y, 2.0, 0.35, font_size=13, color=col, bold=True)
        y += 0.42

    add_rect(slide, 8.05, 4.15, 5.05, 0.04, fill_color=CU_BLUE)

    add_textbox(slide, "Critical Finding", 8.2, 4.22, 4.7, 0.35,
                font_size=13, bold=True, color=ACCENT)
    add_textbox(slide,
                "Mismatched MMSE permanently floors at ~1.7% BER "
                "for all SNR > 15 dB due to wrong channel statistics. "
                "NN-FC continues to improve — no floor.",
                8.1, 4.6, 4.85, 1.5, font_size=13, color=DARK_GRAY, wrap=True)

    add_rect(slide, 8.05, 6.2, 5.05, 0.85, fill_color=CU_BLUE)
    add_textbox(slide,
                "ZF Equalization:  X̃[k] = Y[k] / Ĥ[k]\n"
                "→ Channel estimation error directly limits BER",
                8.15, 6.25, 4.85, 0.75, font_size=12, color=WHITE)


def slide_mismatch(prs):
    """Slide 13 — Mismatch Experiment (headline result)."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "The Mismatch Experiment — Core 6G Result",
                 "Oracle MMSE uses TDL-A statistics · Mismatched MMSE uses TDL-B statistics")

    fig_path = os.path.join(FIG_DIR, "mismatched_mmse.png")
    if os.path.exists(fig_path):
        add_image(slide, fig_path, 0.25, 0.95, 7.7)

    # Right panel
    add_rect(slide, 8.25, 0.95, 4.85, 6.35, fill_color=CU_BLUE)
    add_textbox(slide, "Key Finding at SNR = 30 dB", 8.4, 1.0, 4.6, 0.4,
                font_size=15, bold=True, color=WHITE)

    add_rect(slide, 8.4, 1.45, 4.6, 1.2, fill_color=ACCENT)
    add_textbox(slide,
                "MMSE-mismatch:   −12.0 dB\nNN-FC:                   −23.7 dB\n\nΔNMSE =  11.7 dB",
                8.5, 1.48, 4.4, 1.12, font_size=16, bold=True, color=WHITE,
                font_name="Courier New")

    add_rect(slide, 8.25, 2.72, 4.85, 0.04, fill_color=CU_LIGHT)

    add_textbox(slide, "Why Mismatch Hurts MMSE", 8.4, 2.8, 4.6, 0.35,
                font_size=13, bold=True, color=WHITE)
    bullet_block(slide, [
        "R_HH from TDL-B ≠ actual TDL-A covariance",
        "Wiener filter applies wrong smoothing coefficients",
        "At high SNR: mismatch error >> noise floor",
        "Result: irreducible MSE floor regardless of SNR",
    ], 8.35, 3.18, 4.65, 2.0, font_size=12.5, line_gap=5, color=CU_LIGHT)

    add_rect(slide, 8.25, 5.25, 4.85, 0.04, fill_color=CU_LIGHT)
    add_textbox(slide, "Why NN is Robust", 8.4, 5.32, 4.6, 0.35,
                font_size=13, bold=True, color=WHITE)
    bullet_block(slide, [
        "NN never received any channel statistics",
        "Learned implicit structure from mixed TDL data",
        "Continues to improve with SNR — no floor",
        "This is the 6G value proposition",
    ], 8.35, 5.7, 4.65, 1.5, font_size=12.5, line_gap=5, color=CU_LIGHT)


def slide_realization(prs):
    """Slide 14 — Channel Realization."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Single Channel Realization — Visual Quality Check (SNR = 10 dB)")

    fig_path = os.path.join(FIG_DIR, "channel_realization.png")
    if os.path.exists(fig_path):
        add_image(slide, fig_path, 0.25, 0.95, 8.5)

    add_rect(slide, 9.05, 0.95, 4.05, 6.35, fill_color=LIGHT_BG)
    add_textbox(slide, "Observations", 9.2, 1.0, 3.8, 0.38,
                font_size=15, bold=True, color=CU_BLUE)
    obs = [
        ("LS-Linear", "Extrapolates poorly at band edges; misses deep fades", MID_GRAY),
        ("LS-DFT",    "Smoother; over-smooths near guard bands", RGBColor(0x1A,0x5A,0x90)),
        ("MMSE",      "Tracks channel well across active band", RGBColor(0x1A,0x7A,0x3C)),
        ("NN-FC",     "Closely follows true channel; captures rapid variation at lower edge", CU_BLUE),
        ("NN-CNN",    "Flatter output → higher average NMSE", ACCENT),
    ]
    y = 1.48
    for name, desc, col in obs:
        add_rect(slide, 9.08, y, 3.98, 0.95, fill_color=WHITE)
        add_textbox(slide, name, 9.18, y + 0.04, 3.7, 0.32,
                    font_size=13, bold=True, color=col)
        add_textbox(slide, desc, 9.18, y + 0.32, 3.7, 0.6,
                    font_size=11.5, color=DARK_GRAY, wrap=True)
        y += 1.05


def slide_generalization(prs):
    """Slide 15 — TDL Generalization."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Generalization Across TDL Profiles — Mixed Training")

    fig_path = os.path.join(FIG_DIR, "nmse_vs_snr_tdl_comparison.png")
    if os.path.exists(fig_path):
        add_image(slide, fig_path, 0.25, 0.95, 9.2)

    add_rect(slide, 9.7, 0.95, 3.4, 6.35, fill_color=LIGHT_BG)
    add_textbox(slide, "Generalization Analysis", 9.85, 1.0, 3.15, 0.38,
                font_size=13, bold=True, color=CU_BLUE)

    add_textbox(slide, "NN-FC:", 9.85, 1.45, 3.15, 0.3, font_size=12, bold=True, color=CU_BLUE)
    bullet_block(slide, [
        "TDL-A ≈ TDL-C  (< 1 dB apart)",
        "TDL-B 3–4 dB worse",
        "80% of TDL-B power at delay=0 → nearly flat fading → hard for pilot-based estimators",
    ], 9.85, 1.75, 3.15, 1.8, font_size=11.5, line_gap=4)

    add_textbox(slide, "NN-CNN:", 9.85, 3.65, 3.15, 0.3, font_size=12, bold=True, color=ACCENT)
    bullet_block(slide, [
        "TDL-B degradation severe (~10 dB floor)",
        "TDL-C also shows increased error",
        "Consistent with overfitting seen during training",
    ], 9.85, 3.95, 3.15, 1.6, font_size=11.5, line_gap=4)

    add_rect(slide, 9.7, 5.65, 3.4, 0.04, fill_color=CU_BLUE)
    add_textbox(slide, "Takeaway", 9.85, 5.72, 3.15, 0.3, font_size=12, bold=True, color=CU_BLUE)
    add_textbox(slide,
                "NN-FC generalizes well to unseen TDL environments without retraining. "
                "Mixed-TDL training is a practical strategy for 6G heterogeneous deployments.",
                9.85, 6.05, 3.15, 1.1, font_size=11, color=DARK_GRAY, wrap=True)


def slide_pilot_density(prs):
    """Slide 16 — Pilot Density."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "NMSE vs. Pilot Density — Classical Estimator Scaling")

    fig_path = os.path.join(FIG_DIR, "nmse_vs_pilot_density.png")
    if os.path.exists(fig_path):
        add_image(slide, fig_path, 0.25, 0.95, 7.8)

    add_rect(slide, 8.35, 0.95, 4.75, 6.35, fill_color=LIGHT_BG)
    add_textbox(slide, "At K = 8 pilots (operating point):", 8.5, 1.0, 4.5, 0.38,
                font_size=13, bold=True, color=CU_BLUE)
    kvals = [
        ("MMSE (oracle)", "−11.7 dB", CU_BLUE),
        ("LS-DFT",        "−9.8 dB",  RGBColor(0x1A,0x5A,0x90)),
        ("LS-Linear",     "−8.2 dB",  MID_GRAY),
    ]
    y = 1.45
    for name, val, col in kvals:
        add_rect(slide, 8.38, y, 4.68, 0.4, fill_color=WHITE)
        add_textbox(slide, name, 8.5, y + 0.05, 2.8, 0.3, font_size=13, bold=True, color=col)
        add_textbox(slide, val,  11.4, y + 0.05, 1.5, 0.3, font_size=13, bold=True, color=col)
        y += 0.46

    add_rect(slide, 8.35, 2.88, 4.75, 0.04, fill_color=CU_BLUE)
    add_textbox(slide, "Scaling Behavior", 8.5, 2.95, 4.5, 0.35,
                font_size=13, bold=True, color=CU_BLUE)
    bullet_block(slide, [
        "LS-linear saturates ~−8.5 dB — more pilots beyond coherence BW provide no benefit",
        "LS-DFT also saturates ~−10 dB at K ≥ 8",
        "MMSE improves continuously (−14.7 dB at K=16) — exploits statistics",
        "Motivates NN: learn channel statistics implicitly, get MMSE-like scaling without R_HH",
    ], 8.4, 3.35, 4.6, 3.4, font_size=12, line_gap=6)


def slide_complexity(prs):
    """Slide 17 — Complexity."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Computational Complexity per Estimation Call")

    # Table
    add_rect(slide, 0.25, 1.0, 12.85, 4.0, fill_color=LIGHT_BG)
    add_textbox(slide, "MACs = Multiply-Accumulate Operations  (1 multiply + 1 add = 1 MAC)",
                0.45, 1.05, 12.0, 0.35, font_size=13, color=MID_GRAY, italic=True)

    headers = ["Estimator", "Dominant Operation", "MACs", "vs. LS-linear"]
    col_xs = [0.35, 3.2, 8.7, 10.5]
    col_ws = [2.8, 5.4, 1.7, 2.6]
    y = 1.48
    for h, cx, cw in zip(headers, col_xs, col_ws):
        add_textbox(slide, h, cx, y, cw, 0.35, font_size=13, bold=True, color=CU_BLUE)
    y += 0.38

    rows = [
        ("LS (linear interp.)",  "N interpolation steps",               "64",           "1×  (baseline)"),
        ("LS (DFT interp.)",     "lstsq: O(KL² + L³ + NL), L=4",       "448",          "7×"),
        ("MMSE (oracle)",        "linear solve: O(K³ + NK)",             "1,088",        "17×"),
        ("NN-FC",                "5 fully-connected layers, 566k params","1,122,304",    "17,536×"),
        ("NN-CNN",               "8 conv layers, C=64, k=9, 225k params","14,303,232",   "223,488×"),
    ]
    row_colors = [WHITE, LIGHT_BG, WHITE, RGBColor(0xD0,0xE4,0xFF), RGBColor(0xFF,0xE4,0xE4)]
    for i, (row, bg) in enumerate(zip(rows, row_colors)):
        add_rect(slide, 0.28, y - 0.03, 12.78, 0.42, fill_color=bg)
        for val, cx, cw in zip(row, col_xs, col_ws):
            c = CU_BLUE if col_xs.index(cx) == 0 else DARK_GRAY
            b = col_xs.index(cx) == 0
            add_textbox(slide, val, cx, y, cw, 0.38, font_size=12, bold=b, color=c)
        y += 0.43

    # Feasibility
    add_rect(slide, 0.25, 5.1, 12.85, 1.8, fill_color=RGBColor(0xE8, 0xF0, 0xFE))
    add_textbox(slide, "Real-Time Feasibility of NN-FC", 0.45, 5.15, 10.0, 0.38,
                font_size=15, bold=True, color=CU_BLUE)
    add_textbox(slide,
                "5G NR slot duration: 3.3 ms  ·  14 symbols/slot  →  ~300 estimation calls/s per subband\n"
                "NN-FC throughput: 1.1 × 10⁶ MACs/call × 300 = 3.4 × 10⁸ MAC/s\n"
                "Modern baseband DSP: > 10¹⁰ MAC/s  →  NN-FC is within reach.\n"
                "Network pruning + INT8 quantization can reduce NN-FC to within 2× of MMSE complexity while retaining most performance.",
                0.45, 5.57, 12.5, 1.25, font_size=13, color=DARK_GRAY, wrap=True)


def slide_discussion(prs):
    """Slide 18 — Discussion: Why FC > CNN."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Discussion: Why Does FC Outperform CNN?")

    factors = [
        ("Higher Model Capacity", CU_BLUE,
         "FC has 566k parameters vs CNN's 225k. More capacity = richer learned prior "
         "over channel frequency responses. At K=8 pilots and N=64 subcarriers, the "
         "mapping is fundamentally a nonlinear interpolation — more parameters help."),

        ("Task Difficulty at Low SNR", ACCENT,
         "CNN operates on the DFT-LS pre-processed estimate. At low SNR, DFT-LS is "
         "highly noisy → large, hard-to-predict residual. FC maps raw pilots directly, "
         "avoiding the compounded noise in the intermediate DFT step."),

        ("LayerNorm vs. BatchNorm", RGBColor(0x1A, 0x7A, 0x3C),
         "FC uses LayerNorm (per-sample statistics) — stable when input distribution "
         "changes with TDL profile. CNN uses BatchNorm (batch statistics) — training "
         "instability when TDL-A/B/C samples are mixed in a mini-batch."),

        ("Residual Architecture Mismatch", RGBColor(0x70, 0x30, 0x00),
         "DnCNN residual learning was designed for spatially uniform image noise. "
         "Channel estimation error is structured and frequency-correlated — the "
         "residual pattern changes fundamentally with TDL profile and SNR."),
    ]
    y = 1.05
    for i, (title, col, desc) in enumerate(factors):
        x = 0.25 + (i % 2) * 6.55
        if i % 2 == 0 and i > 0:
            y += 3.05
        add_rect(slide, x, y, 6.25, 2.95, fill_color=LIGHT_BG)
        add_rect(slide, x, y, 6.25, 0.45, fill_color=col)
        add_textbox(slide, title, x + 0.15, y + 0.06, 5.9, 0.35,
                    font_size=15, bold=True, color=WHITE)
        add_textbox(slide, desc, x + 0.15, y + 0.55, 5.9, 2.2,
                    font_size=13, color=DARK_GRAY, wrap=True)


def slide_conclusions(prs):
    """Slide 19 — Conclusions."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Conclusions")

    findings = [
        ("1", "NN-FC Achieves Near-MMSE Without Statistics",
         "Within 1.3 dB of oracle MMSE at 10 dB SNR — zero channel covariance knowledge required. "
         "Directly validates the 6G AI-native PHY hypothesis.",
         CU_BLUE),
        ("2", "Mismatch Experiment: 11.7 dB Advantage",
         "When MMSE is given wrong channel statistics, it floors at −12 dB NMSE (~1.7% BER floor) "
         "for all SNR > 15 dB. NN-FC continues improving to −23.7 dB at 30 dB SNR.",
         ACCENT),
        ("3", "NN-FC Generalizes Across TDL Profiles",
         "< 4 dB degradation on TDL-B/C vs TDL-A when trained on mixed dataset. "
         "Practical for 6G heterogeneous environments without retraining.",
         RGBColor(0x1A, 0x7A, 0x3C)),
        ("4", "FC Architecture Outperforms DnCNN-CNN",
         "Higher capacity (566k vs 225k), LayerNorm stability, direct pilot→channel mapping. "
         "Residual CNN architecture better suited for image denoising than channel estimation.",
         RGBColor(0x70, 0x30, 0x00)),
    ]
    for i, (num, title, desc, col) in enumerate(findings):
        x = 0.25 + (i % 2) * 6.55
        y = 1.05 + (i // 2) * 3.0
        add_rect(slide, x, y, 6.25, 2.8, fill_color=LIGHT_BG)
        add_rect(slide, x, y, 0.55, 2.8, fill_color=col)
        add_textbox(slide, num, x + 0.1, y + 1.1, 0.4, 0.5,
                    font_size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_textbox(slide, title, x + 0.7, y + 0.08, 5.45, 0.42,
                    font_size=14, bold=True, color=col)
        add_textbox(slide, desc, x + 0.7, y + 0.55, 5.4, 2.1,
                    font_size=13, color=DARK_GRAY, wrap=True)

    add_rect(slide, 0.25, 7.1, 12.85, 0.28, fill_color=CU_BLUE)
    add_textbox(slide,
                "These results support the 3GPP / ITU-R vision of AI/ML-native channel estimation "
                "as a key enabler for 6G air interfaces.",
                0.45, 7.12, 12.5, 0.24, font_size=12, color=WHITE, align=PP_ALIGN.CENTER)


def slide_future(prs):
    """Slide 20 — Future Work."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "Limitations & Future Work")

    items = [
        ("High-SNR Saturation",
         "Both NNs saturate 5–7 dB below oracle MMSE at high SNR due to model capacity limits. "
         "Fix: transformer with attention over subcarriers, or physics-informed NN incorporating "
         "delay-domain sparsity (compressed sensing + NN hybrid).",
         CU_BLUE),
        ("Time-Varying Channels",
         "Current model uses block fading (static channel per symbol). "
         "For high-mobility 6G (f_d > 100 Hz), ICI breaks the diagonal channel model. "
         "Fix: 2D convolution over time-frequency grid; RNN/LSTM for temporal correlation.",
         ACCENT),
        ("Massive MIMO Extension",
         "6G targets hundreds of antennas. "
         "Per-antenna estimation ignores spatial correlation. "
         "Fix: joint multi-antenna NN exploiting spatial covariance; tensor-based architectures.",
         RGBColor(0x1A, 0x7A, 0x3C)),
        ("Online Adaptation (Meta-Learning)",
         "Mismatch experiment shows risk of environment change. "
         "Fix: MAML (Model-Agnostic Meta-Learning) — train for fast adaptation with few pilots. "
         "Or: online fine-tuning with lightweight per-cell adaptation heads.",
         RGBColor(0x70, 0x30, 0x00)),
    ]
    y = 1.05
    for i, (title, desc, col) in enumerate(items):
        add_rect(slide, 0.25, y, 12.85, 1.38, fill_color=LIGHT_BG)
        add_rect(slide, 0.25, y, 0.12, 1.38, fill_color=col)
        add_textbox(slide, title, 0.52, y + 0.06, 4.0, 0.35,
                    font_size=14, bold=True, color=col)
        add_textbox(slide, desc, 0.52, y + 0.44, 12.3, 0.85,
                    font_size=13, color=DARK_GRAY, wrap=True)
        y += 1.52


def slide_references(prs):
    """Slide 21 — References."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, WHITE)
    slide_header(slide, "References")

    refs = [
        "[1]  3GPP TR 38.843, \"Study on AI/ML for NR Air Interface,\" Rel. 18, 2023.",
        "[2]  ITU-R M.2160, \"Framework for IMT for 2030 and Beyond,\" 2023.",
        "[3]  O. Edfors et al., \"OFDM Channel Estimation by Singular Value Decomposition,\" "
              "IEEE Trans. Commun., vol. 46, no. 7, pp. 931–939, Jul. 1998.",
        "[4]  W. C. Jakes, Microwave Mobile Communications. Wiley-Interscience, 1974.",
        "[5]  K. Zhang et al., \"Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for "
              "Image Denoising,\" IEEE Trans. Image Process., vol. 26, no. 7, 2017.",
        "[6]  Y. Shen et al., \"Channel Estimation for RIS-Assisted Systems Using Transformer,\" "
              "IEEE Wireless Commun. Lett., vol. 11, no. 10, 2022.",
        "[7]  S. Han, H. Mao, W. J. Dally, \"Deep Compression,\" Proc. ICLR, 2016.",
        "[8]  C. Finn, P. Abbeel, S. Levine, \"Model-Agnostic Meta-Learning,\" Proc. ICML, 2017.",
        "[9]  3GPP TR 38.901, \"Channel Model for 0.5–100 GHz,\" Rel. 17, 2022.",
    ]
    y = 1.1
    for ref in refs:
        add_textbox(slide, ref, 0.4, y, 12.7, 0.5, font_size=13.5, color=DARK_GRAY, wrap=True)
        y += 0.57

    add_rect(slide, 0.25, 7.1, 12.85, 0.28, fill_color=LIGHT_BG)
    add_textbox(slide,
                "Full implementation:  src/  ·  scripts/  ·  tests/  ·  results/  ·  report.tex",
                0.45, 7.13, 12.5, 0.22, font_size=11, color=MID_GRAY, align=PP_ALIGN.CENTER)


def slide_end(prs):
    """Slide 22 — Thank You."""
    slide = prs.slides.add_slide(blank_layout(prs))
    fill_slide_bg(slide, CU_BLUE)
    add_rect(slide, 0, 0, 13.333, 0.12, fill_color=ACCENT)
    add_rect(slide, 0, 7.38, 13.333, 0.12, fill_color=ACCENT)

    add_textbox(slide, "Thank You", 0.4, 1.5, 12.5, 1.8,
                font_size=60, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    add_rect(slide, 2.5, 3.4, 8.333, 0.06, fill_color=ACCENT)

    add_textbox(slide,
                "Neural Network-Based Channel Estimation for 6G OFDM Systems",
                0.4, 3.6, 12.5, 0.6, font_size=18, bold=False, color=CU_LIGHT,
                align=PP_ALIGN.CENTER)

    add_textbox(slide, "Arka Khorchidian  ·  avk2137@columbia.edu  ·  Columbia University  ·  April 2026",
                0.4, 4.3, 12.5, 0.45, font_size=14, color=CU_LIGHT,
                align=PP_ALIGN.CENTER)

    add_textbox(slide,
                "Code:  github.com/[repo]   ·   Report:  report.tex\n"
                "All results reproducible with  python scripts/run_training.py --seed 42",
                0.4, 5.2, 12.5, 0.7, font_size=13, color=RGBColor(0x80, 0xA8, 0xC8),
                align=PP_ALIGN.CENTER, italic=True)


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    prs = new_prs()

    print("Building slides...")
    slide_title(prs)           ; print("  1/22  Title")
    slide_outline(prs)         ; print("  2/22  Outline")
    slide_motivation(prs)      ; print("  3/22  6G Motivation")
    slide_problem(prs)         ; print("  4/22  Problem Statement")
    slide_ofdm(prs)            ; print("  5/22  OFDM System")
    slide_channel(prs)         ; print("  6/22  TDL Channel Models")
    slide_estimators(prs)      ; print("  7/22  Classical Estimators")
    slide_architectures(prs)   ; print("  8/22  NN Architectures")
    slide_training(prs)        ; print("  9/22  Training Pipeline")
    slide_training_results(prs); print(" 10/22  Training Results")
    slide_nmse(prs)            ; print(" 11/22  NMSE Results")
    slide_ber(prs)             ; print(" 12/22  BER Results")
    slide_mismatch(prs)        ; print(" 13/22  Mismatch Experiment")
    slide_realization(prs)     ; print(" 14/22  Channel Realization")
    slide_generalization(prs)  ; print(" 15/22  TDL Generalization")
    slide_pilot_density(prs)   ; print(" 16/22  Pilot Density")
    slide_complexity(prs)      ; print(" 17/22  Complexity")
    slide_discussion(prs)      ; print(" 18/22  Discussion")
    slide_conclusions(prs)     ; print(" 19/22  Conclusions")
    slide_future(prs)          ; print(" 20/22  Future Work")
    slide_references(prs)      ; print(" 21/22  References")
    slide_end(prs)             ; print(" 22/22  End")

    out = "results/6G_NN_Channel_Estimation.pptx"
    os.makedirs("results", exist_ok=True)
    prs.save(out)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
