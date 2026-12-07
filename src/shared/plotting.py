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
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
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
    ax.plot(df[0].mean(axis=1), color=colors[0], linewidth=1.5, linestyle="-")
    ax.plot(df[1].mean(axis=1), color=colors[1], linewidth=1.5, linestyle="--")
    ax.fill_between(
        df[0].index,
        y1=df[0].mean(axis=1),
        y2=df[1].mean(axis=1),
        edgecolor=(25 / 255, 25 / 255, 25 / 255, 0.3),
        facecolor=(220 / 255, 220 / 255, 220 / 255, 0.15),
        linewidth=0.15,
        hatch="..",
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


def bootstrap_intervals(differences, iterations=1000):
    """Pointwise 95% percentile intervals from resampling carers within each year."""
    rng = np.random.default_rng(2021)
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
):
    differences = pd.read_csv(path_to_data, index_col=0)
    differences.index = differences.index.astype(int)
    differences = differences.sort_index().loc[-8:6]
    ci_boots = bootstrap_intervals(differences)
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
    )

    ax.bar(
        neg.index,
        neg_ci.high_ci - neg_ci.low_ci,
        bottom=neg_ci.low_ci,
        color="#3288bd",
        edgecolor="k",
        alpha=0.7,
    )

    pos.plot(
        ax=ax,
        marker="d",
        linewidth=0,
        color="#9e0142",
        markeredgecolor="k",
        markeredgewidth=1,
        markersize=8,
    )

    ax.bar(
        pos.index,
        pos_ci.high_ci - pos_ci.low_ci,
        bottom=pos_ci.low_ci,
        color="#d53e4f",
        edgecolor="k",
        alpha=0.7,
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

        if variance_band:
            legend_elements1.extend(
                [
                    Patch(
                        facecolor="0.9", edgecolor="0.3", hatch="..", label="Vagni and Breen (2021) CI"
                    ),
                    Line2D([0], [0], color="#CF202A", linestyle="dotted", label="Treatment time"),
                ]
            )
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


def plot_EDA_figure(result, df):
    fig = plt.figure(figsize=(14, 10.5))
    gs = gridspec.GridSpec(8, 4, figure=fig)

    ax1 = fig.add_subplot(gs[:4, 0:2])
    ax2 = fig.add_subplot(gs[:4, 2:4])
    ax3 = fig.add_subplot(gs[4:, 0:2])
    ax4 = fig.add_subplot(gs[4:6, 2:4])
    ax5 = fig.add_subplot(gs[6:8, 2:4])

    colors = ["#2b83ba", "#fdae61", "#abdda4", "#d7191c"]

    # Figure a.
    result.plot(kind="bar", stacked=True, edgecolor="k", ax=ax1, color=colors)
    legend_elements1 = [
        Patch(facecolor=colors[0], edgecolor=(0, 0, 0, 1), label=r"0-4 Hours"),
        Patch(facecolor=colors[1], edgecolor=(0, 0, 0, 1), label=r"5-19 Hours"),
        Patch(facecolor=colors[2], edgecolor=(0, 0, 0, 1), label=r"20-49 Hours"),
        Patch(facecolor=colors[3], edgecolor=(0, 0, 0, 1), label=r"50+ Hours"),
    ]
    legend = ax1.legend(
        handles=legend_elements1,
        loc="upper left",
        frameon=True,
        fontsize=11,
        framealpha=1,
        facecolor="w",
        edgecolor=(0, 0, 0, 1),
        ncols=1,
        title="   Care\nIntensity",
    )
    plt.setp(legend.get_title(), fontsize=13)

    # Figure b.
    hb = ax2.hexbin(
        df["hh_inc_deflated"],
        df["ind_inc_deflated"],
        cmap="Spectral_r",
        gridsize=25,
        mincnt=1,
        linewidths=0.15,
        edgecolor="k",
        norm=LogNorm(),
    )
    divider = make_axes_locatable(ax2)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(hb, cax=cax, orientation="vertical")
    cbar.set_label("Number of Observations", fontsize=14)  # Optional: label for colorbar

    intensity = df["care_intensity_t"]
    bands = ["0-4 hours", "5-19 hours", "20-49 hours", "50+hours"]
    for band, color in zip([None, *bands], ["k", *colors]):
        selected = intensity.isna() if band is None else intensity.eq(band)
        income_by_age = (
            df.loc[selected].groupby("dvage", observed=True)["ind_inc_deflated"].mean().dropna()
        )
        if not income_by_age.empty:
            smooth = lowess(income_by_age, income_by_age.index, frac=0.3)
            ax3.plot(smooth[:, 0], smooth[:, 1], color=color)

    legend_elements3 = [
        Line2D([0], [0], color="k", linestyle="-", label="Control Group", lw=1.75),
        Line2D([0], [0], color=colors[0], linestyle="-", label="0-4 Hours", lw=1.75),
        Line2D([0], [0], color=colors[1], linestyle="-", label="5-19 Hours", lw=1.75),
        Line2D([0], [0], color=colors[2], linestyle="-", label="20-49 Hours", lw=1.75),
        Line2D([0], [0], color=colors[3], linestyle="-", label="50+ Hours", lw=1.75),
    ]
    legend = ax3.legend(
        handles=legend_elements3,
        loc="upper right",
        frameon=True,
        fontsize=11,
        framealpha=1,
        facecolor="w",
        edgecolor=(0, 0, 0, 1),
        ncols=1,
        title="   Care\nIntensity",
    )
    plt.setp(legend.get_title(), fontsize=13)
    grouped_df = df.groupby(["care_intensity_t", "sex"], observed=True).size().unstack()
    grouped_df = grouped_df.reindex(index=bands, columns=["female", "male"], fill_value=0)
    index = np.arange(len(grouped_df))
    bar_width = 0.35
    ax4.bar(
        index - bar_width / 2,
        grouped_df["female"],
        bar_width,
        label="Female",
        color=colors[0],
        edgecolor="k",
    )
    ax4.bar(
        index + bar_width / 2,
        grouped_df["male"],
        bar_width,
        label="Male",
        color=colors[3],
        edgecolor="k",
    )
    ax4.set_xticks(index)
    ax4.set_xticklabels(["0-4 Hours", "5-19 Hours", "20-49 Hours", "50+ Hours"])
    legend_elements4 = [
        Patch(facecolor=colors[0], edgecolor=(0, 0, 0, 1), label=r"Female"),
        Patch(facecolor=colors[3], edgecolor=(0, 0, 0, 1), label=r"Male"),
    ]
    ax4.legend(
        handles=legend_elements4,
        loc="upper right",
        frameon=True,
        fontsize=10,
        framealpha=1,
        facecolor="w",
        edgecolor=(0, 0, 0, 1),
        ncols=1,
    )

    ethnicity = np.where(df["ethn_5"] == "white", "White", "Non-White")
    grouped_df = df.groupby(["care_intensity_t", ethnicity], observed=True).size().unstack()
    grouped_df = grouped_df.reindex(index=bands, columns=["White", "Non-White"], fill_value=0)
    index = np.arange(len(grouped_df))
    bar_width = 0.35
    ax5.bar(
        index - bar_width / 2,
        grouped_df["White"],
        bar_width,
        label="White",
        color=colors[0],
        edgecolor="k",
    )
    ax5.bar(
        index + bar_width / 2,
        grouped_df["Non-White"],
        bar_width,
        label="Non-White",
        color=colors[3],
        edgecolor="k",
    )
    ax5.set_xticks(index)
    ax5.set_xticklabels(["0-4 Hours", "5-19 Hours", "20-49 Hours", "50+ Hours"])
    legend_elements5 = [
        Patch(facecolor=colors[0], edgecolor=(0, 0, 0, 1), label=r"White"),
        Patch(facecolor=colors[3], edgecolor=(0, 0, 0, 1), label=r"Non-White"),
    ]
    ax5.legend(
        handles=legend_elements5,
        loc="upper right",
        frameon=True,
        fontsize=10,
        framealpha=1,
        facecolor="w",
        edgecolor=(0, 0, 0, 1),
        ncols=1,
    )

    for ax, title in zip([ax1, ax2, ax3, ax4, ax5], ["a.", "b.", "c.", "d.", "e."]):
        ax.tick_params(width=1, length=8, axis="both", which="major", labelsize=15)
        ax.set_title(title, loc="left", fontsize=22, y=1.025, x=-0.05)
        ax.grid(which="major", linestyle="--", alpha=0.225)

    ax1.set_xlabel("Years since care onset", fontsize=16)
    ax3.set_xlabel("Age", fontsize=16)

    ax1.set_ylabel("Frequency", fontsize=16)
    ax4.set_ylabel("Frequency", fontsize=16)
    ax5.set_ylabel("Frequency", fontsize=16)
    ax2.set_ylabel("Individual Monthly Income", fontsize=16)
    ax3.set_ylabel("Individual Monthly Income", fontsize=16)
    ax2.set_xlabel("Household Monthly Income", fontsize=16)
    ax1.set_xticklabels(result.index, rotation=0)

    def pound_formatter(x, pos):
        return "£{:,.1f}k".format(x / 1000)

    ax3.yaxis.set_major_formatter(ticker.FuncFormatter(pound_formatter))
    ax1.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{x / 1000:,.0f}k"))
    ax2.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"£{x / 1000:,.0f}k"))
    ax2.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"£{x / 1000:,.0f}k"))
    ax4.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{x / 1000:,.0f}k"))
    ax5.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{x / 1000:,.0f}k"))
    ax2.xaxis.set_major_locator(ticker.MaxNLocator(5))
    ax3.xaxis.set_major_locator(ticker.MaxNLocator(5))

    ax1.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=5))
    ax2.yaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=6))
    ax3.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6))

    sns.despine(fig=fig)
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.55)
    fig.savefig(output_dir("figures") / "eda_figure.pdf", bbox_inches="tight")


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
