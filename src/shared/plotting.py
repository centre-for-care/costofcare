import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
from matplotlib import patches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LogNorm
from statsmodels.nonparametric.smoothers_lowess import lowess

from .paths import output_dir


mpl.rcParams["font.family"] = "Liberation Sans"


def load_trajectories(filename1, filename2):
    df_synths = pd.read_csv(filename1, index_col="year")
    df_synths = df_synths.loc[-8:6]
    df_treats = pd.read_csv(filename2, index_col="year")
    df_treats = df_treats.loc[-8:6]
    return [df_synths, df_treats]


def plot_trajectories(df, ax, xlabel, ylabel, title, legend=False, n_cols=1, loc="lower left"):
    mpl.rcParams["font.family"] = "Liberation Sans"
    ax.axvline(x=0, linestyle="--", color="k", alpha=1, linewidth=1)
    colors = ["#5e4fa2", "#9e0142", "#ffffbf"]
    control, = ax.plot(df[0].mean(axis=1), color=colors[0], linewidth=1.5, linestyle="-", label="Control")
    treated, = ax.plot(df[1].mean(axis=1), color=colors[1], linewidth=1.5, linestyle="--", label="Treatment")
    difference = ax.fill_between(
        df[0].index,
        y1=df[0].mean(axis=1),
        y2=df[1].mean(axis=1),
        edgecolor=(25 / 255, 25 / 255, 25 / 255, 0.3),
        facecolor=(220 / 255, 220 / 255, 220 / 255, 0.15),
        linewidth=0.15,
        hatch="..",
        label="Difference",
    )
    ax.set_title(title, loc="left", fontsize=22)
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"£{x:,.0f}"))
    ax.set_title(title, loc="left", fontsize=22)
    if "Employed" in ylabel:
        ax.yaxis.set_major_formatter("£{x:1.0f}")
    ax.grid(linestyle="--", color="k", alpha=0.1, zorder=0)
    ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    ax.tick_params(axis="both", labelsize=14, rotation=0)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_xlabel(xlabel, fontsize=15)
    if legend:
        legend_elements = [
            Line2D([0], [0], linewidth=1, color=colors[0], label=r"Control"),
            Line2D([0], [0], linewidth=1, color=colors[1], label=r"Treatment"),
            patches.Patch(
                facecolor=(220 / 255, 220 / 255, 220 / 255, 0.2),
                edgecolor=(0 / 255, 0 / 255, 0 / 255, 0.75),
                hatch="..",
                linewidth=0.15,
                label="Difference",
            ),
        ]
        ax.legend(
            handles=legend_elements,
            loc=loc,
            frameon=True,
            fontsize=10,
            framealpha=1,
            facecolor="w",
            edgecolor="k",
            handletextpad=0.25,
            ncols=n_cols,
        )
    return [control, treated, difference]


def plot_variance_band(path_to_data, path_to_wvar, ax):
    colors = ["#41558c", "#E89818", "#CF202A"]
    differences = pd.read_csv(path_to_data, index_col=0).loc[-8:6]
    wvar = pd.read_csv(path_to_wvar, index_col=0).loc[-8:6]
    differences.mean(axis=1).plot(color=colors[0], ax=ax)
    bvar = differences.var(axis=1)
    total_var = pd.concat([wvar, bvar], axis=1).sum(axis=1)
    row_n = differences.count(axis=1)
    total_se = (total_var / row_n).apply(math.sqrt)
    ax.axvline(x=0, linestyle="dotted", color=colors[2])
    ax.axhline(y=0, linestyle="dotted", color=colors[2])
    ax.fill_between(
        x=differences.index,
        y1=differences.mean(axis=1) + (1.96 * total_se),
        y2=differences.mean(axis=1) - (1.96 * total_se),
        edgecolor=(25 / 255, 25 / 255, 25 / 255, 0.3),
        facecolor=(220 / 255, 220 / 255, 220 / 255, 0.15),
        alpha=0.15,
        hatch="..",
    )
    ax.yaxis.set_major_formatter("£{x:1.0f}")
    ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    sns.despine(ax=ax)


def bootstrap_intervals(differences, iterations=1000, *, seed=2021):
    """Pointwise 95% percentile intervals from resampling carers within each year."""
    rng = np.random.default_rng(seed)
    intervals = []
    for _, row in differences.iterrows():
        observations = row.dropna().to_numpy()
        if observations.size:
            # Work in batches to bound memory for large cohorts.
            means = []
            for start in range(0, iterations, 50):
                count = min(50, iterations - start)
                draws = rng.choice(observations, size=(count, observations.size))
                means.extend(draws.mean(axis=1))
            intervals.append(np.percentile(means, [2.5, 97.5]))
        else:
            intervals.append((np.nan, np.nan))
    return pd.DataFrame(intervals, index=differences.index, columns=["low_ci", "high_ci"])


def plot_effect(
    path_to_data,
    ax,
    ylabel,
    title,
    xlabel="Treatment Time (t)",
    legend=False,
    n_cols=2,
    loc="lower left",
    variance_band=False,
    intervals=None,
):
    differences = pd.read_csv(path_to_data, index_col=0)
    differences.index = differences.index.astype(int)
    differences = differences.sort_index().loc[-8:6]
    if intervals is None:
        ci_boots = bootstrap_intervals(differences)
    else:
        if not intervals.index.equals(differences.index):
            raise ValueError(f"Published interval years differ from the estimates in {path_to_data}")
        ci_boots = intervals
    means = differences.mean(axis=1)

    neg = means[means.index < 0]
    pos = means[means.index >= 0]

    neg_ci = ci_boots.loc[neg.index]
    pos_ci = ci_boots.loc[pos.index]

    neg.plot(
        ax=ax,
        marker="o",
        linewidth=0,
        color="#5e4fa2",
        markeredgecolor="k",
        markeredgewidth=1,
        markersize=8,
        label="Pre-treatment estimate",
    )

    pre_estimate = ax.lines[-1]
    pre_interval = ax.bar(
        neg.index,
        neg_ci.high_ci - neg_ci.low_ci,
        bottom=neg_ci.low_ci,
        color="#3288bd",
        edgecolor="k",
        alpha=0.7,
        label="Pre-treatment 95% CI",
    )

    pos.plot(
        ax=ax,
        marker="d",
        linewidth=0,
        color="#9e0142",
        markeredgecolor="k",
        markeredgewidth=1,
        markersize=8,
        label="Post-treatment estimate",
    )

    post_estimate = ax.lines[-1]
    post_interval = ax.bar(
        pos.index,
        pos_ci.high_ci - pos_ci.low_ci,
        bottom=pos_ci.low_ci,
        color="#d53e4f",
        edgecolor="k",
        alpha=0.7,
        label="Post-treatment 95% CI",
    )

    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_xlabel(xlabel, fontsize=15)
    ax.set_title(title, fontsize=22, loc="left")
    ax.grid(which="major", linestyle="--", alpha=0.225)

    if "share" in path_to_data.name:
        ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{x:,.2f}%"))
    elif "placebo" in path_to_data.name:
        ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"£{x:,.2f}"))
    else:
        ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"£{x:,.0f}"))

    ax.tick_params(axis="both", labelsize=14, rotation=0)
    sns.despine(ax=ax)

    extra_handles = []
    if variance_band:
        extra_handles = [
            Patch(facecolor="0.9", edgecolor="0.3", hatch="..", label="Vagni and Breen (2021) CI"),
            Line2D([0], [0], color="#CF202A", linestyle="dotted", label="Treatment time"),
        ]
    if legend is True:
        legend_elements1 = [
            Patch(facecolor="#3288bd", edgecolor="k", label="Pre-Treatment\n    CI (95%)", alpha=0.7),
            Patch(facecolor="#d53e4f", edgecolor="k", label="Post-Treatment\n    CI (95%)", alpha=0.7),
            Line2D(
                [0],
                [0],
                color="#5e4fa2",
                lw=0,
                linestyle="-",
                markersize=10,
                marker="o",
                markeredgecolor="k",
                markeredgewidth=1,
                label="Pre-Treatment\n   Coefficient",
                alpha=1,
            ),
            Line2D(
                [0],
                [0],
                color="#9e0142",
                lw=0,
                linestyle="-",
                markersize=10,
                marker="d",
                markeredgecolor="k",
                markeredgewidth=1,
                label="Post-Treatment\n   Coefficient",
                alpha=1,
            ),
        ]

        legend_elements1.extend(extra_handles)
        ax.legend(
            handles=legend_elements1,
            loc=loc,
            frameon=True,
            fontsize=10,
            framealpha=1,
            facecolor="w",
            edgecolor=(0, 0, 0, 1),
            ncols=n_cols,
        )

    ax.axhline(y=0, color="k", linestyle="--", linewidth=1)

    y_min, y_max = ax.get_ylim()
    y_range = y_max - y_min
    ax.set_ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)
    return [pre_estimate, pre_interval, post_estimate, post_interval, *extra_handles]


@mpl.rc_context(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Liberation Sans", "Arial", "DejaVu Sans"],
        "font.weight": "normal",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.titlecolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.labelcolor": "black",
        "pdf.use14corefonts": False,
        "pdf.fonttype": 42,
    }
)
def plot_EDA_figure(result, df):
    """Draw the five descriptive panels in manuscript Figure 2."""
    bands = ["0-4 hours", "5-19 hours", "20-49 hours", "50+hours"]
    band_labels = ["0–4", "5–19", "20–49", "50+"]
    # Original care-intensity colours and ordering in the paper's descriptive figure.
    band_colors = ["#2b83ba", "#fdae61", "#abdda4", "#d7191c"]
    band_styles = ["-", (0, (5, 1.6)), (0, (3.1, 1.3)), "-"]
    control_color = "black"
    control_style = (0, (2, 1.4))

    # Work close to the manuscript's text width so labels survive PDF scaling.
    fig = plt.figure(figsize=(7.1, 5.2), facecolor="white")
    grid = fig.add_gridspec(
        2,
        2,
        left=0.093,
        right=0.978,
        top=0.94,
        bottom=0.10,
        width_ratios=(1, 1.04),
        height_ratios=(1, 1.11),
        wspace=0.34,
        hspace=0.52,
    )
    event_ax = fig.add_subplot(grid[0, 0])
    income_grid = grid[0, 1].subgridspec(1, 3, width_ratios=(1, 0.045, 0.15), wspace=0.12)
    income_ax = fig.add_subplot(income_grid[0, 0])
    color_ax = fig.add_subplot(income_grid[0, 1])
    age_ax = fig.add_subplot(grid[1, 0])
    groups_grid = grid[1, 1].subgridspec(2, 1, hspace=0.50)
    sex_ax = fig.add_subplot(groups_grid[0])
    ethnicity_ax = fig.add_subplot(groups_grid[1], sharex=sex_ax, sharey=sex_ax)

    for ax, letter in zip((event_ax, income_ax, age_ax, sex_ax, ethnicity_ax), "abcde"):
        ax.set_title(f"{letter}.", loc="left", fontsize=11, weight="bold", pad=6)
        ax.tick_params(labelsize=8.1, width=0.6, length=3, direction="out", pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.6)
        ax.set_axisbelow(True)
        ax.grid(True, which="major", linestyle="--", color="#b0b0b0", alpha=0.35, linewidth=0.5)

    # In this panel the heights are sums of survey weights, in interview time.
    counts = result.loc[:, bands].sort_index()
    positions = counts.index.to_numpy()
    bottom = np.zeros(len(counts))
    for band, color, label in zip(bands, band_colors, band_labels):
        heights = counts[band].to_numpy()
        event_ax.bar(
            positions,
            heights,
            bottom=bottom,
            width=0.77,
            color=color,
            edgecolor=tuple(0.6 * channel for channel in mpl.colors.to_rgb(color)),
            linewidth=0.4,
            label=label,
        )
        bottom += heights
    event_ax.set_ylim(0, 1.14 * bottom.max())
    event_ax.set_xticks(positions[positions % 2 == 0])
    if 0 in counts.index:
        event_ax.annotate(
            "Onset",
            xy=(0, counts.loc[0].sum()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    event_ax.xaxis.set_major_formatter(
        lambda x, _: f"+{int(x)}" if x > 0 else f"{int(x)}".replace("-", "−")
    )
    event_ax.set(xlabel="Interview relative to care onset", ylabel="Weighted interviews")
    event_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))

    def abbreviated_count(value, _):
        return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"

    # Each hexagon contains the unweighted number of valid income pairs.
    density = income_ax.hexbin(
        df["hh_inc_deflated_raw"],
        df["ind_inc_deflated"],
        gridsize=25,
        mincnt=1,
        cmap="Spectral_r",
        norm=LogNorm(),
        edgecolors=(0, 0, 0, 0.25),
        linewidths=0.15,
    )
    colorbar = fig.colorbar(density, cax=color_ax)
    ticks = np.power(10, np.arange(0, int(np.floor(np.log10(density.get_array().max()))) + 1))
    colorbar.set_ticks(ticks, labels=[abbreviated_count(value, None) for value in ticks])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=7.4, length=2, width=0.55, pad=2)
    colorbar.outline.set_linewidth(0.5)
    colorbar.set_label("Interviews per hexagon", fontsize=7.9, labelpad=4)

    income_ax.set(xlabel="Household income (£/month)", ylabel="Labour income (£/month)")
    income_ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    income_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 4, 5, 10]))
    income_ax.set_ylim(top=income_ax.yaxis.get_majorticklocs()[-1])
    income_ax.xaxis.set_major_formatter(abbreviated_count)
    income_ax.yaxis.set_major_formatter(abbreviated_count)

    intensity = df["care_intensity_t"]
    series = [
        (intensity.eq(band), color, style, label)
        for band, color, style, label in zip(bands, band_colors, band_styles, band_labels)
    ]
    series.append((df["treated_ok"].eq(0), control_color, control_style, "Control"))
    for mask, color, style, label in series:
        mean_income = df.loc[mask].groupby("dvage", observed=True)["ind_inc_deflated"].mean().dropna()
        if not mean_income.empty:
            smooth = lowess(mean_income, mean_income.index, frac=0.3)
            age_ax.plot(
                smooth[:, 0], smooth[:, 1], color=color, linestyle=style, linewidth=1.6, label=label
            )
    age_ax.set(xlabel="Age (years)", ylabel="Mean labour income (£/month)")
    age_ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
    age_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    age_ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))

    for ax, corner in ((event_ax, "upper left"), (age_ax, "upper right")):
        key = ax.legend(
            loc=corner,
            title="Hours/week at onset" if ax is event_ax else "Hours/week",
            title_fontsize=7.6,
            fontsize=7.7,
            handlelength=1.65,
            handletextpad=0.5,
            labelspacing=0.25,
            borderpad=0.35,
            borderaxespad=0.45,
            facecolor="white",
            edgecolor="black",
            frameon=True,
            framealpha=1,
        )
        key.get_frame().set_linewidth(0.55)

    # These are person-interview counts across observed waves. Exclude unknown categories.
    ethnicity = df["ethn_5"].map(
        {
            "white": "White",
            "asian": "Non-White",
            "black": "Non-White",
            "mixed": "Non-White",
            "other": "Non-White",
        }
    )
    x = np.arange(len(bands))
    for ax, group, levels, labels in [
        (sex_ax, df["sex"], ["female", "male"], ["Female", "Male"]),
        (ethnicity_ax, ethnicity, ["White", "Non-White"], ["White", "Non-White"]),
    ]:
        totals = pd.crosstab(intensity, group).reindex(index=bands, columns=levels, fill_value=0)
        # Match the blue and red bar fills in manuscript Figures 3 and 4.
        for offset, level, label, color in zip([-0.19, 0.19], levels, labels, ["#3288bd", "#d53e4f"]):
            ax.bar(
                x + offset,
                totals[level],
                width=0.36,
                facecolor=mpl.colors.to_rgba(color, 0.7),
                edgecolor="k",
                linewidth=0.55,
                label=label,
            )
        key = ax.legend(
            loc="upper right",
            ncols=2,
            fontsize=7.8,
            frameon=True,
            framealpha=1.0,
            facecolor="white",
            edgecolor="black",
            borderpad=0.18,
            borderaxespad=0.1,
            handlelength=0.9,
            columnspacing=0.8,
            handletextpad=0.35,
        )
        key.get_frame().set_linewidth(0.55)
        ax.set_ylabel("Interviews")
        ax.yaxis.set_major_formatter(abbreviated_count)
    sex_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    sex_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 4, 5, 10]))
    ethnicity_ax.set_xticks(x, band_labels)
    ethnicity_ax.set_xlabel("Weekly care hours at onset")
    event_ax.yaxis.set_major_formatter(abbreviated_count)
    for ax in (event_ax, income_ax, age_ax, sex_ax, ethnicity_ax):
        ax.xaxis.label.set_size(8.5)
        ax.yaxis.label.set_size(8.5)

    fig.savefig(output_dir("figures") / "eda_figure.pdf")
    plt.close(fig)


def make_weighted_intensity_table(df):
    observations = df.loc[df["reindex"].between(-8, 8)]
    frequency = pd.crosstab(
        observations["reindex"],
        observations["care_intensity_t"],
        values=observations["weight_yearx"],
        aggfunc="sum",
    )
    bands = ["0-4 hours", "5-19 hours", "20-49 hours", "50+hours"]
    frequency = frequency.reindex(columns=bands).fillna(0)
    frequency.to_csv(output_dir("tables") / "weighted_frequency.csv")
    return frequency


def axis_sdid_plotter(df, ax, ylabel, title, xlabel="", legend=False):
    estimates = df.rename(columns=str.strip).sort_values("final_reindex")
    years = estimates["final_reindex"]
    ax.axvline(0, color="k", linestyle="--", linewidth=1)
    for group, color in (("Control", "#5e4fa2"), ("Treatment", "#9e0142")):
        ax.plot(
            years,
            estimates[group],
            color=color,
            marker="o",
            markersize=9,
            markerfacecolor="white",
            markeredgecolor="k",
            label=f"{group} group",
        )
    ax.set(ylabel=ylabel, xlabel=xlabel, xticks=years)
    ax.set_title(title, fontsize=22, loc="left")
    ax.tick_params(axis="both", labelsize=12)
    ax.xaxis.label.set_size(15)
    ax.yaxis.label.set_size(15)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("£{x:,.0f}"))
    ax.grid(which="major", linestyle="--", alpha=0.225)
    if legend:
        ax.legend(loc="upper right", fontsize=10, ncols=2, framealpha=1)
    sns.despine(ax=ax)
    return ax


def axis_did_plotter(df, ax, ylabel, title, xlabel="", legend=False):
    # The Stata export also includes Pre_avg and Post_avg summaries.
    event_rows = df.index.astype(str).str.fullmatch(r"T[mp]\d+")
    estimates = df.loc[event_rows].copy()
    estimates.index = [
        -int(label[2:]) if label.startswith("Tm") else int(label[2:]) for label in estimates.index
    ]
    estimates.sort_index(inplace=True)
    for mask, name, fill, edge, marker in (
        (estimates.index < 0, "Pre-treatment", "#3288bd", "#5e4fa2", "o"),
        (estimates.index >= 0, "Post-treatment", "#d53e4f", "#9e0142", "d"),
    ):
        group = estimates.loc[mask]
        lower = group["[95% conf."]
        upper = group["interval]"]
        ax.bar(
            group.index,
            upper - lower,
            bottom=lower,
            color=fill,
            edgecolor="k",
            alpha=0.7,
            label=f"{name} 95% CI",
        )
        ax.plot(
            group.index,
            group["Coefficient"],
            linewidth=0,
            color=edge,
            marker=marker,
            markeredgecolor="k",
            markersize=8,
            label=f"{name} coefficient",
        )
    ax.set(ylabel=ylabel, xlabel=xlabel, xticks=estimates.index)
    ax.set_title(title, fontsize=22, loc="left")
    ax.tick_params(axis="both", labelsize=12)
    ax.xaxis.label.set_size(15)
    ax.yaxis.label.set_size(15)
    ax.axhline(0, color="k", linestyle="--", linewidth=1)
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("£{x:,.0f}"))
    ax.grid(which="major", linestyle="--", alpha=0.225)
    if legend:
        ax.legend(loc="upper right", fontsize=10, ncols=2, framealpha=1)
    sns.despine(ax=ax)
    return ax
