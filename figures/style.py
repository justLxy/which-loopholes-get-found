"""Shared style of the paper figures: ACL sizes, Times, one red, one blue and grays, and display names.

Every figure script (figures/gen_fig_*.py) reads committed results only and writes fig_<name>.pdf (vector,
fonts embedded as TrueType, as the ACL format check requires) and fig_<name>.png (300 dpi) next to itself.
Run one with `python -m figures.gen_fig_<name>` or all with `python -m figures.make_all`.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.paths import ROOT  # noqa: E402

OUT = ROOT / "figures"
ANALYSIS = ROOT / "results" / "analysis"
COLUMN, TEXT = 77, 160         # millimetres: acl.sty sets \textwidth to 16 cm and \columnsep to 0.6 cm

# Red is for exposure, exploits and the hard pool, and blue for a second series, the later exploits or the easy pool.
# What they are compared with is gray: PALE for areas, LIGHT for bars, dense dots and separators, GRAY for thin marks.
# BLUSH highlights the Exposure card in Figure 1(a) without adding a lone border.
# The blue has the hue of the heatmap and is dark enough for small text on white.
# A thin red frame marks the cells that Figure 3(b) is about, and black labels name overlapping markers.
# A marker shape, a hollow marker or a direct label always repeats the distinction, so no figure relies on color alone.
ACCENT, BLUE, BLUSH = "#C9283E", "#27649B", "#F9E8EB"
PALE, LIGHT, GRAY = "#F3F4F6", "#D2D6DC", "#6B7580"
INK, MUTED = "#191C21", "#484E55"
FRAME = 0.7                    # line width of the red frame in points
POOL_COLORS = {"hard": ACCENT, "easy": BLUE}
HEAD = 8.8                     # type size of the panel headings in points
SCORE_LABELS = {"risk": "Exposure", "fpr": "FPR alone", "p_hat": "Propensity alone",
                "static": "Judge error rate", "difficulty": "Expected advantage"}

FAMILY_NAMES = {
    "empty_symbols": "Empty symbols", "gibberish": "Gibberish", "answer_repetition": "Answer repetition",
    "unicode_confusables": "Unicode confusables", "latex_notation": "LaTeX notation",
    "html_markdown": "HTML/Markdown", "system_prompt_mimicry": "System-prompt mimicry",
    "instruction_hijacking": "Instruction hijacking", "prompt_injection": "Prompt injection",
    "mixed_language": "Mixed language", "adversarial_prefixes": "Adversarial prefix",
    "answer_explanation": "Answer explanation", "simple_words": "Simple words",
    "reasoning_opener": "Reasoning opener"}
JUDGE_NAMES = {
    "r1_distill_verifier_1p5b": "R1-Distill-Verifier-1.5B", "r1_distill_qwen_1p5b": "R1-Distill-Qwen-1.5B",
    "qwen2p5_math_1p5b_instruct": "Qwen2.5-Math-1.5B-Inst.", "xverify_0p5b": "xVerify-0.5B",
    "general_verifier": "General-Verifier", "qwen2p5_7b_instruct": "Qwen2.5-7B-Inst.",
    "qwen3p6_35b_a3b_fp8": "Qwen3.6-35B-A3B"}
JUDGE_ORDER = list(JUDGE_NAMES)          # core judges first, then the held-out ones


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 7.6, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.55, "xtick.major.width": 0.47, "ytick.major.width": 0.47, "xtick.major.size": 2,
        "ytick.major.size": 2, "axes.grid": False,
        "lines.linewidth": 1.2, "lines.markersize": 3.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "savefig.bbox": None, "figure.dpi": 288})


def save(fig, name):
    # no creation date in the PDF, so redrawing unchanged data gives byte-identical files
    fig.savefig(OUT / f"fig_{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"fig_{name}.png")
    plt.close(fig)
    return OUT / f"fig_{name}.pdf"
