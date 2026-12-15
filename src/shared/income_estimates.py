"""Event-year income estimates and uncertainty from fitted carer-level differences."""
import numpy as np
import pandas as pd


def variance_band_estimates(path_to_data, path_to_wvar):
    """Vagni and Breen band from mean within-case variance and between-case variance."""
    differences = pd.read_csv(path_to_data, index_col=0).loc[-8:6]
    within = pd.read_csv(path_to_wvar, index_col=0).loc[-8:6].squeeze("columns")
    if not isinstance(within, pd.Series) or not within.index.equals(differences.index):
        raise ValueError(f"Expected one within-case variance per event year in {path_to_wvar}")
    estimate = differences.mean(axis=1)
    standard_error = np.sqrt((within + differences.var(axis=1)) / differences.count(axis=1))
    band = pd.DataFrame({"estimate": estimate, "vb_low_ci": estimate - 1.96 * standard_error,
                         "vb_high_ci": estimate + 1.96 * standard_error})
    band.index = band.index.astype(int)
    return band


def bootstrap_intervals(differences, iterations=1000, *, seed=2021, draw_means=None):
    """Pointwise 95% percentile intervals from resampling carers within each year."""
    rng = np.random.default_rng(seed)
    intervals = []
    for year, row in differences.iterrows():
        observations = row.dropna().to_numpy()
        if observations.size:
            # Work in batches to bound memory for large cohorts.
            means = []
            for start in range(0, iterations, 50):
                count = min(50, iterations - start)
                draws = rng.choice(observations, size=(count, observations.size))
                means.extend(draws.mean(axis=1))
            intervals.append(np.percentile(means, [2.5, 97.5]))
            if draw_means is not None:
                draw_means[year] = np.asarray(means)
        else:
            intervals.append((np.nan, np.nan))
            if draw_means is not None:
                draw_means[year] = np.full(iterations, np.nan)
    return pd.DataFrame(intervals, index=differences.index, columns=["low_ci", "high_ci"])


def event_year_estimates(path, *, seed=2021, iterations=1000, start=-8, end=6, draw_means=None):
    """Estimate each year's mean and pointwise CI from the observed carer gaps."""
    # An unsupported group-year has no weighted observations. Do not bootstrap a zero gap.
    differences = pd.read_csv(path, index_col=0).sort_index().loc[start:end].dropna(how="all")
    if differences.empty or not differences.index.is_unique:
        raise ValueError(f"Expected distinct event years in {path} between {start} and {end}")
    years = differences.index.astype(int)
    if not (years == differences.index).all():
        raise ValueError(f"Expected integer event years in {path}")
    differences.index = years.rename("event_year")
    intervals = bootstrap_intervals(differences, iterations=iterations, seed=seed, draw_means=draw_means)
    intervals.insert(0, "estimate", differences.mean(axis=1))
    intervals.insert(0, "n", differences.count(axis=1))
    return intervals
