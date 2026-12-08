"""Daniel Valdenegro's individual synthetic control estimator, adapted from 396536b.

sc() and isc() accept the case dictionaries from the original get_control_clean.
The survey pipeline prepares matched sets in arrays and calls fit_case() to
avoid reshaping the panel for every carer. Both paths solve the penalised or
unpenalised model with the local SciPy implementation, including the donor
resamples and placebo assignments.
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

if __package__:
    from .isc_weights import penalized_weights, unpenalized_weights
else:  # Coauthor scripts import isc_lib directly from this directory.
    from isc_weights import penalized_weights, unpenalized_weights


SERIES = ("treats", "synths", "diffs", "w_treats", "w_synths", "w_diffs")
CASE_KEYS = {"rmses": "rmse", "synths": "synth", "treats": "treated", "diffs": "diff",
             "w_diffs": "w_diff", "w_treats": "w_treated", "w_synths": "w_synth",
             "boots_vars": "boots_var", "placebo_avs": "placebos"}


def nearest_controls(donor_histories, treated_history, k_n):
    """Return donor positions from Daniel's k nearest records, including the carer in k."""
    k = min(k_n, len(donor_histories))
    if k < 2:
        return None
    # For a unique cut-off, squared distances select the same set without
    # rebuilding a tree for every carer. Use Daniel's KDTree order for exact ties.
    delta = donor_histories - treated_history
    distances = np.einsum("ij,ij->i", delta, delta)
    threshold = np.partition(np.r_[0., distances], k - 1)[k - 1]
    nearby = np.flatnonzero(distances <= threshold)
    if len(nearby) + 1 == k:
        return nearby
    tree = KDTree(np.vstack([treated_history, donor_histories]), leaf_size=30, metric="euclidean")
    selection = tree.query(treated_history[None, :], k=k, return_distance=False)[0]
    if 0 not in selection:
        return None
    return np.sort(selection[selection != 0] - 1)


def fitted_weights(means, donors, treated, penalty=0.01):
    """Fit the baseline penalised model to pre-care predictor means."""
    return penalized_weights(means[:, donors], means[:, treated], penalty)


def _matched_effects(means, outcomes, pre, weight, draws, rng, penalized, penalty, placebo_order,
                     *, missing_outcomes=False):
    """Fit a carer, resample eligible donors, and optionally reassign treatment."""
    donors = np.arange(1, len(outcomes))

    def synthetic(treated, controls):
        if penalized:
            w = fitted_weights(means, controls, treated, penalty)
        else:
            w = unpenalized_weights(means[:, controls], means[:, treated],
                                    outcomes[controls][:, pre].T, outcomes[treated, pre])
        if missing_outcomes:
            # Daniel sums observed donor contributions, with no renormalisation.
            return np.nansum(outcomes[controls].T * w, axis=1)
        return outcomes[controls].T @ w

    synth = synthetic(0, donors)
    treated = outcomes[0]
    diff = treated - synth
    result = dict(zip(SERIES, (treated, synth, diff, treated * weight, synth * weight, diff * weight),
                      strict=True))
    if draws:
        sampled = rng.choice(donors, size=(draws, len(donors)), replace=True)
        # Repeated values and a computed zero SD guarantee the same equal
        # weights in every resample, which has the same number of donors.
        constant = np.ptp(means, axis=1) == 0
        if np.any(np.ascontiguousarray(means[constant]).std(axis=1, ddof=1) == 0):
            uniform = np.full(len(donors), 1 / len(donors))
            sampled_outcomes = outcomes[sampled].transpose(0, 2, 1)
            if missing_outcomes:
                trajectories = np.nansum(sampled_outcomes * uniform, axis=2)
            else:
                trajectories = sampled_outcomes @ uniform
        else:
            trajectories = [synthetic(0, controls) for controls in sampled]
        # Subtracting each trajectory from the fixed treated income leaves its
        # within-carer variance unchanged. Daniel uses the sample variance.
        if missing_outcomes:
            result["boots_vars"] = pd.DataFrame(treated - trajectories).var().to_numpy()
        else:
            result["boots_vars"] = np.var(trajectories, axis=0, ddof=1)
    if placebo_order is not None:
        gaps = [outcomes[unit] - synthetic(unit, placebo_order[placebo_order != unit])
                for unit in placebo_order]
        mean_gap = pd.DataFrame(gaps).mean().to_numpy() if missing_outcomes else np.mean(gaps, axis=0)
        result["placebo_avs"] = mean_gap * weight
    return result


def fit_case(values, events, weight, target_index, placebo, draws, rng, *, unpenalized=False):
    """Fit a preselected survey case on its model's observed interview window.

    Rows are the carer followed by donors in respondent-ID order. Feature and
    time axes retain all observed pre-care and post-care interviews. The caller
    supplies the reproducible generator for this respondent's donor resamples.
    """
    pre = events < 0
    means = values[:, :, pre].mean(axis=2).T
    order = np.arange(len(values)) if placebo else None
    return _matched_effects(means, values[:, target_index, :], pre, weight, draws, rng,
                            not unpenalized, 0.01, order)


def sc(data_object, penalized=False, reduction=False, k_n=500, lambda_=0.01, placebo=False, *, rng=None):
    """Fit one original case dictionary on observed event years −8 through +8.

    The dictionary has the keys data, weight, treat_time, target_var and treat_id.
    A supplied NumPy generator controls the 50 donor resamples. Without one,
    np.random.seed controls the draws as it did in the original entry point.
    """
    data = data_object["data"].copy()
    sample_weights = data_object["weight"].copy()
    data.index.names = ["var", "year"]
    t_time = data_object["treat_time"]
    target_var = data_object["target_var"]
    treated_unit = data_object["treat_id"]
    data.index = data.index.map(lambda idx: (idx[0], idx[1] - t_time))
    sample_weights.index = sample_weights.index - t_time
    data = data.sort_index().loc[pd.IndexSlice[:, -8:8], :]
    event_years = data.index.get_level_values("year")
    if len(event_years) == 0 or not (event_years < 0).any():
        return None
    min_year, max_year = int(event_years.min()), int(event_years.max())
    if reduction:
        try:
            pre_care = data.loc[pd.IndexSlice[:, :-1], :]
            tree = KDTree(pre_care.T, leaf_size=30, metric="euclidean")
            # The first column is the carer in the original get_control_clean dictionary.
            indices = tree.query(pre_care.T.iloc[:1], k=min(k_n, data.shape[1] - 1),
                                 return_distance=False)[0]
            data = data.iloc[:, indices]
        except ValueError:
            return None
    melted = data.reset_index().melt(id_vars=["var", "year"], var_name="pidp")
    panel = melted.pivot(index=["year", "pidp"], columns="var", values="value").reset_index()
    panel = panel.sort_values(["pidp", "year"]).reset_index(drop=True)
    controls = panel.loc[panel.pidp != treated_unit, "pidp"].unique().tolist()
    if not controls:
        return None
    try:
        # Each covariate is averaged over observed pre-care interviews for each
        # respondent. Keep each observed outcome year for the subsequent fit.
        predictors = panel.columns.drop(["year", "pidp"])
        pre_care = panel.loc[panel.year.isin(range(min_year, 0))]
        predictor_means = pre_care.groupby("pidp")[predictors].mean().T
        observed = panel.loc[panel.year.isin(range(min_year, max_year + 1))]
        income = observed.pivot(index="year", columns="pidp", values=target_var)
        means = np.column_stack([predictor_means[treated_unit], predictor_means[controls]])
        outcomes = np.column_stack([income[treated_unit], income[controls]]).T
        calendar = income.index
        survey_weights = sample_weights["weight_yearx"]
        aligned_weights = survey_weights.reindex(calendar).to_numpy(dtype=float)
        # The original placebo loop visits all controls, then the treated unit.
        order = np.r_[1:len(outcomes), 0] if placebo else None
        fit = _matched_effects(means, outcomes, calendar < 0, aligned_weights, 50,
                               np.random if rng is None else rng, penalized, lambda_, order,
                               missing_outcomes=np.isnan(outcomes).any())
    except (ValueError, KeyError, ZeroDivisionError):
        return None
    # The historical API keeps the respondent's ID on the treated series and
    # uses the union of interview years when applying their survey weights.
    treated_series = data[treated_unit].loc[target_var]
    synth = pd.Series(fit["synths"], index=calendar)
    diff = treated_series - synth
    return {"rmse": np.sqrt(np.mean(np.square(diff.iloc[:-1]))), "synth": synth,
            "treated": treated_series, "diff": diff, "w_diff": survey_weights.mul(diff).rename("weight_yearx"),
            "w_treated": survey_weights.mul(treated_series).rename("weight_yearx"),
            "w_synth": survey_weights.mul(synth).rename("weight_yearx"),
            "boots_var": pd.Series(fit["boots_vars"], index=calendar),
            "placebos": (pd.Series(fit["placebo_avs"], index=calendar, name="weight_yearx")
                         .reindex(survey_weights.index.union(calendar)) if placebo else None)}


def isc(data_objects, penalized=False, reduction=False, k_n=500, lambda_=0.01, placebo=False, *, seed=None):
    """Collect results in input order. A seed selects the paper's per-respondent donor draws."""
    results = {key: [] for key in CASE_KEYS}
    for data in data_objects:
        rng = None
        if seed is not None:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(data["treat_id"])]))
        case = sc(data, penalized, reduction, k_n, lambda_, placebo, rng=rng)
        if case is not None:
            for key, name in CASE_KEYS.items():
                results[key].append(case[name])
    return results
