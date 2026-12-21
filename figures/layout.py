"""Place panels and annotations at their final printed size, in mm from the top left."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator

from figures import style


def major_ticks_only(ax):
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())


class Canvas:
    """Use data coordinates inside axes and physical units for shared labels, keys and rules."""

    def __init__(self, height, width=style.TEXT):
        style.setup()
        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")

    def xy(self, x, y):
        return x / self.width, 1 - y / self.height

    def axes(self, x, y, width, height):
        ax = self.fig.add_axes([*self.xy(x, y + height), width / self.width, height / self.height])
        ax.tick_params(pad=1.35, colors="#31373E")
        ax.spines[["bottom", "left"]].set_color("#586169")
        return ax

    def position(self, ax, x, y):
        """Convert a data point to page coordinates after setting axis limits and scales."""
        u, v = self.fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
        return u * self.width, (1 - v) * self.height

    def text(self, x, y, label, size=7.35, color=style.INK, bold=False, ha="left", **kwargs):
        return self.fig.text(*self.xy(x, y), label, fontsize=size, color=color, ha=ha, va="center",
                             fontweight="bold" if bold else "normal", **kwargs)

    def box(self, left, right, top, bottom, fc="white", ec="none", lw=0.6, z=-1, ls="-"):
        self.fig.add_artist(Rectangle(self.xy(left, bottom), (right - left) / self.width,
                                      (bottom - top) / self.height, facecolor=fc, edgecolor=ec, lw=lw, ls=ls,
                                      transform=self.fig.transFigure, zorder=z))

    def line(self, x1, y1, x2, y2, color=style.GUIDE, lw=0.5, ls="-", z=0):
        self.fig.add_artist(Line2D(*zip(self.xy(x1, y1), self.xy(x2, y2)), transform=self.fig.transFigure,
                                   color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", dash_capstyle="butt"))

    def arrow(self, x1, y1, x2, y2, color=style.INK, lw=0.7, ls="-"):
        self.fig.add_artist(FancyArrowPatch(self.xy(x1, y1), self.xy(x2, y2), arrowstyle="-|>", mutation_scale=6,
                                            shrinkA=0, shrinkB=0, transform=self.fig.transFigure, color=color,
                                            lw=lw, linestyle=ls, zorder=1))

    def marker(self, x, y, marker, color, size=4, ec=style.INK, lw=0.45):
        u, v = self.xy(x, y)
        self.fig.add_artist(Line2D([u], [v], transform=self.fig.transFigure, ls="none", marker=marker,
                                   ms=size, mew=lw, mfc=color, mec=ec, zorder=3))

    def save(self, name):
        print(f"wrote {style.save(self.fig, name)}")
