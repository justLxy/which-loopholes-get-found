"""Rebuild all seven PDF and PNG figures from committed results with python -m figures.make_all."""

# Support both the module invocation and running this file directly.
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures import (
    gen_fig_auroc,
    gen_fig_fpr_heatmap,
    gen_fig_h1,
    gen_fig_h2_h3,
    gen_fig_prospective,
    gen_fig_seeds,
    gen_fig_summary,
)

# in the order of the figure numbers
MODULES = (gen_fig_summary, gen_fig_fpr_heatmap, gen_fig_h1, gen_fig_auroc, gen_fig_prospective, gen_fig_h2_h3,
           gen_fig_seeds)


def main():
    for module in MODULES:
        module.main()


if __name__ == "__main__":
    main()
