"""Panel grids shared by the synthetic-control results notebook and manuscript replay."""
from string import ascii_lowercase

import matplotlib.pyplot as plt

from .figure_style import MANUSCRIPT_STYLE, add_shared_legend
from .plotting import load_trajectories, plot_effect, plot_trajectories, plot_variance_band


def inputs_present(paths, output, results_dir):
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        print(f"Skipped {output}. Missing in {results_dir}: {', '.join(missing)}")
    return not missing


@plt.rc_context(MANUSCRIPT_STYLE)
def draw_result_grid(results_dir, figures_dir, filename, series, *, kind='effect', variance_band=False, columns=2, separator=False,
              first_letter='a', intervals_by_panel=None, start_year=-8):
    if kind == 'trajectory':
        prefixes = ['w_synths', 'w_treats']
    elif kind == 'placebo':
        prefixes = ['placebo_avs']
    else:
        prefixes = ['w_diffs', 'boots_vars'] if variance_band else ['w_diffs']
    paths = [[results_dir / f'{prefix}_{outcome}_{suffix}.csv' for prefix in prefixes]
             for outcome, suffix, label in series]
    if not inputs_present((path for pair in paths for path in pair), filename, results_dir):
        return

    rows = len(series) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(14, 4.1 * rows), squeeze=False)
    for index, (ax, (_, _, label), files) in enumerate(zip(axes.flat, series, paths)):
        letter = f'{ascii_lowercase[ascii_lowercase.index(first_letter) + index]}.'
        if kind == 'trajectory':
            handles = plot_trajectories(load_trajectories(*files), ax, 'Treatment Time (t)', label, letter)
        else:
            if variance_band:
                plot_variance_band(*files, ax)
            if kind == 'placebo':
                label = f'Placebo: {label}'
            intervals = None if intervals_by_panel is None else intervals_by_panel[index]
            handles = plot_effect(files[0], ax, label, letter, variance_band=variance_band,
                                  intervals=intervals, start_year=start_year)
        if index == 0:
            key_handles = handles

    fig.tight_layout(w_pad=1.8, h_pad=2.0)
    if separator:
        middle = rows // 2
        upper = min(ax.get_tightbbox().y0 for ax in axes[middle - 1])
        lower = max(ax.get_tightbbox().y1 for ax in axes[middle])
        y = (upper + lower) / (2 * fig.bbox.height)
        fig.add_artist(plt.Line2D([0.08, 0.98], [y, y], transform=fig.transFigure,
                                  color='0.7', linewidth=0.8))
    add_shared_legend(fig, key_handles)
    fig.savefig(figures_dir / filename, bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)
