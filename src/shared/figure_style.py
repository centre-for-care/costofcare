"""Typography for manuscript figures drawn at a 14-inch working width."""
from matplotlib.patches import Rectangle

MANUSCRIPT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 15,
    "axes.labelsize": 15,
    "axes.titlesize": 22,
    "axes.titleweight": "bold",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 12,
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.titlecolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "legend.labelcolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "pdf.use14corefonts": False,
}


def add_shared_legend(fig, handles):
    """Add a key above the finished panels. Export with bbox_inches='tight'."""
    fig.canvas.draw()
    content = fig.get_tightbbox()  # Figure bounds in inches, including labels.
    center = (content.x0 + content.x1) / (2 * fig.get_figwidth())
    bottom = (content.y1 + 10 / 72) / fig.get_figheight()
    two_rows = len(handles) == 6
    legend = fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(center, bottom),
        ncols=3 if two_rows else len(handles), fontsize=13, frameon=False,
        handleheight=1.4 if two_rows else 0.7,
        borderaxespad=0, borderpad=0, columnspacing=1.5, labelspacing=0.5,
        handlelength=1.8, handletextpad=0.5,
    )
    if two_rows:
        # Equal row boxes align all baselines regardless of which labels have descenders.
        # Keep the CI swatches at their single-row height, centred on the marker baseline.
        swatch_height = 0.7 * legend.get_texts()[0].get_fontsize()
        for handle in legend.legend_handles:
            if isinstance(handle, Rectangle):
                marker_center = (handle.get_height() + handle.get_y()) / 2
                handle.set_height(swatch_height)
                handle.set_y(marker_center - swatch_height / 2)
    return legend
