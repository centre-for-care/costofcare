"""Donor-pool fit, measured runtime and reuse in Supplementary Figure S1."""
from ast import literal_eval

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from shared.figure_style import MANUSCRIPT_STYLE


outcome_labels = {'ii': 'Individual income', 'hhi': 'Household income'}
outcome_colors = {'ii': '#3288bd', 'hhi': '#d53e4f'}
outcome_lines = {'ii': ('-', 'o'), 'hhi': ('--', 'D')}
simulation_color = '#5e4fa2'
baseline_seeds = {'hhi': 32943, 'ii': 65018}
pool_sizes = (10, 300)
metrics = {'rmse': 'RMSPE', 'time': 'Runtime (seconds)'}
reuse_bins = [0, 1, 2, 4, 9, 19, np.inf]
reuse_labels = ['1', '2', '3–4', '5–9', '10–19', '20+']


def baseline_run(outcome, search_roots):
    for root in search_roots:
        folder = root / 'baseline'
        profiles = sorted(folder.glob(f'logsearch_out_{outcome}_300_*.csv'))
        if profiles:
            seed = baseline_seeds[outcome]
            preferred = folder / f'logsearch_out_{outcome}_300_{seed}.csv'
            if preferred in profiles:
                return preferred, seed
            if len(profiles) == 1:
                return profiles[0], int(profiles[0].stem.rsplit('_', 1)[1])
            raise ValueError(f'Select a seed in baseline_seeds for {outcome} in {folder}.')
    raise FileNotFoundError(f'Run profile_donor_pool.py for {outcome} with K up to 300.')


def simulation_ids(cell):
    # NumPy arrays in archived CSVs use whitespace. List-form CSVs use commas.
    values = cell.strip()
    if ',' in values:
        return literal_eval(values)
    return [int(token) for token in values.removeprefix('[').removesuffix(']').split()]


def reuse_shares(per_donor):
    """Percentage of distinct selected donors in each selection-count category."""
    groups = pd.cut(per_donor, bins=reuse_bins, labels=reuse_labels)
    return groups.value_counts(sort=False, normalize=True).mul(100)


def reuse_by_seed(folder, k, seeds):
    shares = {}
    for seed in seeds:
        path = folder / f'ids_{k}_{seed}_sim.csv'
        selections = pd.read_csv(path, usecols=['pool_ids'])['pool_ids'].map(simulation_ids)
        per_donor = selections.explode().value_counts()
        shares[seed] = reuse_shares(per_donor)
    return pd.DataFrame(shares).agg(['mean', 'min', 'max'], axis=1)


def read_profiles(search_roots):
    baseline_fit = {}
    baseline_reuse = {}
    for outcome in outcome_labels:
        profile, seed = baseline_run(outcome, search_roots)
        baseline_fit[outcome] = pd.read_csv(profile, usecols=['n', *metrics]).sort_values('n')
        for k in pool_sizes:
            path = profile.with_name(f'ids_freq_{outcome}_{k}_{seed}.csv')
            selections = pd.read_csv(path, usecols=['ids'])['ids'].map(literal_eval)
            baseline_reuse[outcome, k] = reuse_shares(selections.explode().value_counts())

    simulation_runs = [root / 'simulation' / 'longsim' for root in search_roots]
    simulation_dir = next((p for p in simulation_runs if (p / 'fit_data.csv').is_file()), None)
    if simulation_dir is None:
        raise FileNotFoundError('Run simulate_donor_pools.py to produce fit_data.csv.')

    simulation_fit = pd.read_csv(simulation_dir / 'fit_data.csv', usecols=['n', 'seed', *metrics])
    simulation_stats = simulation_fit.groupby('n')[list(metrics)].agg(['mean', 'min', 'max'])
    simulation_reuse = {
        k: reuse_by_seed(simulation_dir, k, simulation_fit.loc[simulation_fit.n == k, 'seed'].unique())
        for k in pool_sizes
    }
    return baseline_fit, baseline_reuse, simulation_stats, simulation_reuse


def format_profile(ax, metric, ylabel):
    ax.set_xscale('log')
    ax.set_xticks([3, 10, 30, 100, 300], labels=['3', '10', '30', '100', '300'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(10, color='0.35', linestyle=':', linewidth=1, zorder=1)
    ax.set_ylabel(ylabel)
    if metric == 'time':
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,g}'))
        ax.set_xlabel('Donor pool size (K)')
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))


def format_reuse(ax, k):
    ax.set_yticks(range(len(reuse_labels)), labels=reuse_labels)
    ax.set_ylim(len(reuse_labels) - 0.4, -0.6)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlim(-3.5, 103.5)
    ax.set_ylabel(f'Selections per donor\n(K = {k})')
    if k == pool_sizes[-1]:
        ax.set_xlabel('Share of selected donors (%)')


def column_key(ax, title, handles):
    ax.set_axis_off()
    ax.text(0, .99, title, transform=ax.transAxes, va='top', weight='bold', fontsize=12)
    ax.legend(handles=handles, loc='lower left', ncols=1, frameon=False,
              borderaxespad=0, borderpad=0, labelspacing=.25, handlelength=2.3)


def draw_empirical(axes, fit, reuse):
    handles = []
    for row, metric in enumerate(metrics):
        ax = axes[row + 1]
        format_profile(ax, metric, 'RMSPE (£)' if metric == 'rmse' else metrics[metric])
        for outcome, series in fit.items():
            style, marker = outcome_lines[outcome]
            line, = ax.plot(series['n'], series[metric], color=outcome_colors[outcome],
                            linestyle=style, marker=marker, markersize=3.5,
                            markeredgecolor='black', markeredgewidth=.4, label=outcome_labels[outcome])
            if row == 0:
                handles.append(line)
    column_key(axes[0], 'UKHLS income models', handles)
    for ax, k in zip(axes[3:], pool_sizes):
        format_reuse(ax, k)
        for outcome, offset in zip(outcome_labels, (-.17, .17)):
            ax.plot(reuse[outcome, k], np.arange(len(reuse_labels)) + offset,
                    linestyle='none', marker=outcome_lines[outcome][1], markersize=4.8,
                    color=outcome_colors[outcome], markeredgecolor='black', markeredgewidth=.45)


def draw_simulated(axes, fit, reuse):
    for row, metric in enumerate(metrics):
        ax = axes[row + 1]
        format_profile(ax, metric, 'RMSPE (model units)' if metric == 'rmse' else metrics[metric])
        stats = fit[metric]
        ax.fill_between(stats.index, stats['min'], stats['max'], color=simulation_color,
                        alpha=.22, linewidth=0)
        mean, = ax.plot(stats.index, stats['mean'], color=simulation_color, marker='o',
                        markersize=3.4, markeredgecolor='black', markeredgewidth=.4, label='Mean')
    spread = Patch(facecolor=simulation_color, alpha=.28, label='Min–max (band or whiskers)')
    column_key(axes[0], 'Simulated data', [mean, spread])
    for ax, k in zip(axes[3:], pool_sizes):
        format_reuse(ax, k)
        stats = reuse[k]
        center = stats['mean']
        ax.errorbar(center, np.arange(len(reuse_labels)),
                    xerr=[center - stats['min'], stats['max'] - center],
                    fmt='o', color=simulation_color, markeredgecolor='black', markeredgewidth=.5,
                    capsize=2.3, markersize=4.8, elinewidth=1.2, zorder=3)


def draw_profiles(search_roots, fig_dir, *, simulation_only_export=False, show=False):
    baseline_fit, baseline_reuse, simulation_fit, simulation_reuse = read_profiles(search_roots)
    style = {**MANUSCRIPT_STYLE, 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 11,
             'xtick.labelsize': 8.7, 'ytick.labelsize': 8.7, 'legend.fontsize': 8.8,
             'axes.linewidth': .65, 'lines.linewidth': 1.2, 'axes.labelpad': 3,
             'xtick.major.size': 2.6, 'ytick.major.size': 2.6}
    exports = [('baseline_and_simulation_log_scale.pdf', True)]
    if simulation_only_export:
        exports.append(('simulation_log_scale.pdf', False))
    with plt.rc_context(style):
        for filename, include_empirical in exports:
            cols = 2 if include_empirical else 1
            fig, axes = plt.subplots(5, cols, figsize=(3.65 * cols, 8.15), squeeze=False,
                                     gridspec_kw={'height_ratios': [.60, 1.1, 1.1, 1.35, 1.35]})
            fig.subplots_adjust(left=.116 if include_empirical else .23, right=.985, bottom=.065,
                                top=.99, hspace=.46, wspace=.37)
            if include_empirical:
                draw_empirical(axes[:, 0], baseline_fit, baseline_reuse)
            draw_simulated(axes[:, -1], simulation_fit, simulation_reuse)
            if include_empirical:
                # Align seconds across the empirical and simulated benchmarks.
                emp, sim = axes[2]
                low, high = zip(emp.get_ylim(), sim.get_ylim())
                emp.set_ylim(min(low), max(high))
                sim.set_ylim(emp.get_ylim())

            for ax, letter in zip(axes[1:].flat, 'abcdefgh' if include_empirical else 'bdfh'):
                ax.set_title(f'{letter}.', loc='left', pad=2)
                ax.set_axisbelow(True)
                ax.grid(color='#b0b0b0', alpha=.40, linestyle='--', linewidth=.45)
            fig.savefig(fig_dir / filename, metadata={'CreationDate': None})
            if show:
                plt.show()
            plt.close(fig)
