"""Shared style for the final report's figures (IEEE two-column page, print)."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

COL = 3.5      # one IEEE column, inches
PAGE = 7.16    # two columns
INK, INK2, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, ORANGE, AQUA, GREY = '#257de0', '#f47230', '#00b894', '#9a9a9a'
BAND = '#ececec'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIX Two Text', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})


def interval(ax, y, est, lo, hi, color, marker='o', size=3.6, lw=1.2):
    """Horizontal point estimate with a 95% interval."""
    ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle='round', zorder=2)
    ax.plot([lo, hi], [y, y], '|', color=color, ms=3.5, mew=0.8, zorder=2)
    ax.plot([est], [y], marker=marker, color=color, ms=size, mew=0, zorder=3)
