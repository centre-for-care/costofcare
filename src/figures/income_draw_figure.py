"""Compare the observed income effect with Monte Carlo draws in Figure S18."""
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from shared.figure_style import MANUSCRIPT_STYLE


EVENT_YEARS = pd.Index(range(-8, 7))
PRE_CARE, FROM_ONSET = '#5e4fa2', '#9e0142'
BAND_FILL, BAND_EDGE, DRAW_COLOR = '#edf0f2', '#818d96', '#75838e'
CONNECTOR = '#414354'


def mean_effect(file):
    effects = pd.read_csv(file, index_col=0).sort_index()
    mean = effects.loc[-8:6].mean(axis=1)
    if not mean.index.equals(EVENT_YEARS) or not np.isfinite(mean).all():
        raise ValueError(f'Expected a finite mean for each event year from −8 to +6 in {file}')
    return mean


def effect_markers():
    return tuple(Line2D([], [], color=CONNECTOR, linewidth=1.25, marker=marker,
                        markerfacecolor=color, markeredgecolor='black', markeredgewidth=.45,
                        markersize=4.6)
                 for marker, color in [('o', PRE_CARE), ('d', FROM_ONSET)])


def draw_income_draws(reference_file, draw_directory, destination, *, show=False):
    draw_files = sorted(draw_directory.glob('w_diffs_ind_inc_deflated*.csv'))
    if len(draw_files) != 500:
        raise ValueError(f'Figure S18 requires 500 Monte Carlo draws in {draw_directory}, found {len(draw_files)}.')
    reference = mean_effect(reference_file)
    draws = pd.concat([mean_effect(file) for file in draw_files], axis=1, ignore_index=True)
    years = draws.index

    style = {**MANUSCRIPT_STYLE, 'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 12,
             'xtick.labelsize': 8.7, 'ytick.labelsize': 8.7, 'legend.fontsize': 8.8,
             'axes.linewidth': .7, 'xtick.major.size': 3, 'ytick.major.size': 3}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.15, 3.25))
        fig.subplots_adjust(left=.105, right=.985, bottom=.18, top=.76, wspace=.13)
        markers = effect_markers()
        band_and_draw = (Patch(facecolor=BAND_FILL, edgecolor=BAND_EDGE, linewidth=.65),
                         Line2D([], [], color=DRAW_COLOR, linewidth=.65))

        for ax, letter, tail in zip(axes, ('a.', 'b.'), (.025, .005)):
            low, high = draws.quantile([tail, 1 - tail], axis=1).to_numpy()
            inside = draws.ge(low, axis=0).all() & draws.le(high, axis=0).all()
            ax.fill_between(years, low, high, facecolor=BAND_FILL, zorder=1)
            ax.plot(years, draws.loc[:, inside], color=DRAW_COLOR, linewidth=.3, alpha=.11, zorder=2)
            ax.plot(years, low, years, high, color=BAND_EDGE, linewidth=.75, zorder=3)
            ax.axhline(0, color='black', linestyle='--', linewidth=.65, zorder=4)
            ax.axvline(0, color='#cf202a', linestyle=':', linewidth=.95, zorder=4)
            ax.plot(years, reference, color=CONNECTOR, linewidth=1.3, zorder=5)
            for selected, point in zip((years < 0, years >= 0), markers):
                ax.plot(years[selected], reference[selected], linestyle='none', marker=point.get_marker(),
                        markerfacecolor=point.get_markerfacecolor(), markeredgecolor='black',
                        markeredgewidth=.45, markersize=4.6, zorder=6)

            coverage = f'{1 - 2 * tail:.0%}'
            ax.legend([markers, band_and_draw],
                      ['Estimated income effect', f'{coverage} envelope · {inside.sum()} draws'],
                      handler_map={markers: HandlerTuple(ndivide=None, pad=.06),
                                   band_and_draw: HandlerTuple(ndivide=1)},
                      loc='lower center', bbox_to_anchor=(.5, 1.035), ncols=1, frameon=False,
                      borderaxespad=0, borderpad=0, handlelength=2.35, handletextpad=.6,
                      labelspacing=.35)
            ax.set_title(letter, loc='left', y=1.08, pad=5)
            ax.set_xlabel('Years from first report of care')
            ax.set_xticks(range(-8, 7, 2))
            ax.set_xlim(-8.55, 6.55)
            ax.set_axisbelow(True)
            ax.grid(which='major', color='#b0b0b0', alpha=.40, linestyle='--', linewidth=.5)

        axes[0].set_ylabel('Individual income effect (£/month)')
        axes[0].yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
        axes[0].yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        fig.savefig(destination, bbox_inches='tight', pad_inches=.05, metadata={'CreationDate': None})
        if show:
            plt.show()
        plt.close(fig)
