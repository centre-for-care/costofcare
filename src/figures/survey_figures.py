"""Survey characteristics (Figure 2) and staggered DiD event estimates (Figure S23)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from shared.figure_style import MANUSCRIPT_STYLE
from shared.plotting import axis_did_plotter, axis_sdid_plotter, make_weighted_intensity_table, plot_EDA_figure


def draw_survey(panel_file, figures_dir, tables_dir):
    columns = [
        "reindex", "care_intensity_t", "treated_ok", "weight_yearx",
        "ind_inc_deflated", "dvage", "sex", "ethn_5",
    ]
    with pd.read_stata(panel_file, iterator=True) as reader:
        if "hh_inc_deflated_raw" in reader.variable_labels():
            panel = reader.read(columns=[*columns, "hh_inc_deflated_raw"])
        else:
            # The archived panel stores unequivalised income under its older name.
            panel = reader.read(columns=[*columns, "hh_inc_deflated", "hh_inc", "cpih"])
            archived = panel["hh_inc_deflated"]
            deflated = panel.pop("hh_inc") / panel.pop("cpih") * 100
            paired = archived.notna() & deflated.notna()
            if not deflated[paired].gt(0).any() or not np.allclose(archived[paired], deflated[paired]):
                raise ValueError("Cannot verify unequivalised household income in this panel.")
            panel = panel.rename(columns={"hh_inc_deflated": "hh_inc_deflated_raw"})

    frequency = make_weighted_intensity_table(panel, destination=tables_dir / "weighted_frequency.csv")
    plot_EDA_figure(frequency.loc[:6], panel, destination=figures_dir / "eda_figure.pdf")

def native_did_events(model_inputs, outcome, intensity):
    group = {"li": 1, "mli": 2, "mhi": 3, "hi": 4}[intensity]
    variable = {"ii": "ind", "hi": "hh"}[outcome]
    path = model_inputs / f"did_{variable}_g{group}_events.csv"
    rows = pd.read_csv(path).set_index("event")
    event_names = [f"Tm{-t}" if t < 0 else f"Tp{t}" for t in range(-8, 7)]
    rows = rows.loc[event_names]
    valid = np.isfinite(rows[["estimate", "standard_error"]]).all().all() and rows.standard_error.gt(0).all()
    if len(rows) != len(event_names) or not valid:
        raise ValueError(f"Invalid DiD event study in {path}")
    width = norm.ppf(0.975) * rows.standard_error
    full = pd.DataFrame({"Coefficient": rows.estimate, "[95% conf.": rows.estimate - width,
                         "interval]": rows.estimate + width})
    # The manuscript's Stata event-study export printed seven significant digits.
    return full.map(lambda value: float(format(value, ".7g")))


def draw_did(input_dir, destination, *, method="did", workbooks=False, show=False):
    """Native event estimates are the input for the manuscript. Also support the original workbook notebook."""
    if method == "sdid" and not workbooks:
        raise ValueError("The optional synthetic DiD comparison uses its own workbooks.")
    plot_panel = {"did": axis_did_plotter, "sdid": axis_sdid_plotter}[method]
    panels = [
        (outcome, intensity, f"{label} Income\n({level} Intensity)")
        for outcome, label in (("ii", "Individual"), ("hi", "Household"))
        for intensity, level in (("hi", "High"), ("mhi", "Medium-High"), ("mli", "Medium-Low"), ("li", "Low"))
    ]

    with plt.rc_context({**MANUSCRIPT_STYLE, "figure.constrained_layout.h_pad": 10 / 72}):
        fig, axes = plt.subplots(4, 2, figsize=(14, 16.5), layout="constrained")
        for i, (ax, (outcome, intensity, label)) in enumerate(zip(axes.flat, panels)):
            if workbooks:
                workbook = input_dir / f"{method}_{outcome}_{intensity}.ods"
                estimates = pd.read_excel(workbook, engine="odf", index_col=0)
            else:
                estimates = native_did_events(input_dir, outcome, intensity)
            plot_panel(estimates, ax, label, f"{'abcdefgh'[i]}.", "Treatment Time (t)")
            ax.tick_params(labelsize=14)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=len(handles), frameon=False)
        fig.savefig(destination, metadata={"CreationDate": None})
        if show:
            plt.show()
        plt.close(fig)
