"""Regression cases from Daniel Valdenegro's sc at project commit 396536b."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.stage_3_synthetic_controls.isc_lib import isc, nearest_controls, sc
from src.stage_3_synthetic_controls import fit_effects
from src.stage_3_synthetic_controls.fit_effects import (
    HOUSEHOLD, INDIVIDUAL, NEIGHBOUR_RECORDS, Model, employment_cohorts, robustness_samples,
)


class IntensityAndSettingTest(unittest.TestCase):
    def test_s3_to_s6_rank_and_fit_on_observed_years_minus_eight_to_minus_one(self):
        # With ten donors competing for nine places, including year -9 would
        # exclude donor 1. Years -8 and -1 alone should select donors 1 to 9.
        years = np.array([-9, -8, -1, 0, 1])
        ids = np.repeat(np.arange(11), len(years))
        events = np.tile(years, 11)
        income = np.where((ids == 1) & (events == -9), 1000., ids)
        data = pd.DataFrame({
            "pidp": ids, "year": 2018 + events, "year_treated": 2018,
            "year_treat_reindex": 4, "ever_treated": ids == 0, "weight_yearx": 1.,
            "aidhrs_recoded_4": "50+", "aidhrs_recoded_5": "50-99",
            INDIVIDUAL: income, HOUSEHOLD: income, fit_effects.EQUIVALISED: income,
            "ieqmoecd_dv": 1., **{key: 0. for key in fit_effects.PREDICTORS},
        })
        for model in fit_effects.models():
            if model.family not in ("pooled", "upper_hours", "setting"):
                continue
            frame = data.assign(aidhh_recoded="yes" if model.subgroup == "hhc" else "no",
                                aidxhh_recoded="yes" if model.subgroup == "xhhc" else "no")
            with (
                self.subTest(model=model),
                patch.object(fit_effects, "fit_case", wraps=fit_effects.fit_case) as fit,
                patch.object(fit_effects, "write_fits"),
            ):
                fit_effects.fit_model(frame, model, Path(), 2021, 0)
                fit.assert_called_once()
                values, times, _, target = fit.call_args.args[:4]
                np.testing.assert_array_equal(times, [-8, -1, 0, 1])
                np.testing.assert_array_equal(values[1:, target, 0], np.arange(1, 10))

    def test_both_settings_use_gross_income_and_retain_household_eligibility(self):
        for group in ("hhc", "xhhc"):
            for outcome, eligibility in ((INDIVIDUAL, None), (HOUSEHOLD, "ieqmoecd_dv")):
                with self.subTest(group=group, outcome=outcome):
                    model = Model("setting", outcome, group)
                    self.assertEqual(model.source_outcome, outcome)
                    self.assertEqual(model.household_eligibility_field, eligibility)


class VarianceBandTest(unittest.TestCase):
    def test_baseline_averages_variances_of_interview_weighted_donor_draws(self):
        years = np.arange(-2, 3)
        ids = np.repeat(np.arange(5), len(years))
        events = np.tile(years, 5)
        weights = np.array([[0., .5, 1., 2., np.nan], [1., 2., .5, 0., 1.]])
        data = pd.DataFrame({
            "pidp": ids, "year": 2018 + events, "year_treated": 2018,
            "year_treat_reindex": 3, "ever_treated": ids < 2, "aidhrs_recoded_4": "20-49",
            "weight_yearx": 1., fit_effects.SHARE: ids.astype(float),
            **{key: 0. for key in fit_effects.PREDICTORS},
        })
        data.loc[ids < 2, "weight_yearx"] = weights.ravel()
        # The two nearest donors have outcomes 2 and 3 and receive equal weights.
        variances = []
        for pid, weight in enumerate(weights):
            rng = np.random.default_rng([2021, pid])
            synthetic = rng.choice([2., 3.], size=(50, 2)).mean(axis=1)
            gaps = (pid - synthetic[:, None]) * weight
            variances.append(gaps.var(axis=0, ddof=1))
        with TemporaryDirectory() as tmp:
            model = Model("baseline", fit_effects.SHARE, "")
            fit_effects.fit_model(data, model, Path(tmp), 2021, 50)
            path = Path(tmp) / "primary/boots_vars_inc_share_mhi.csv"
            actual = pd.read_csv(path, index_col=0).iloc[:, 0]
            np.testing.assert_allclose(actual.loc[years], np.nanmean(variances, axis=0))


class AgeSupportTest(unittest.TestCase):
    def test_zero_gap_is_retained_only_when_the_group_year_has_weight(self):
        from src.shared.income_estimates import event_year_estimates

        # The same zero gap is genuine in year 5 and unsupported in year 6.
        values = {"treats": [10., 11.], "w_treats": [10., 0.], "w_synths": [10., 0.], "w_diffs": [0., 0.]}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fit_effects.write_fits(directory, "income", "age", [(1, [5, 6], values)],
                                   weight_totals={5: 1., 6: 0.})
            for key in ("w_treats", "w_synths", "w_diffs"):
                data = pd.read_csv(directory / f"{key}_income_age.csv", index_col=0)
                self.assertTrue(data.loc[6].isna().all())
            raw = pd.read_csv(directory / "treats_income_age.csv", index_col=0)
            self.assertEqual(raw.loc[6].iloc[0], 11.)
            draws = {}
            estimates = event_year_estimates(directory / "w_diffs_income_age.csv", draw_means=draws)
            self.assertEqual(estimates.index.tolist(), [5])
            self.assertEqual(set(draws), {5})
            self.assertEqual(estimates.loc[5, "estimate"], 0.)


class EmploymentModelTest(unittest.TestCase):
    def test_employment_settings_do_not_change_baseline(self):
        labour = Model("employment", INDIVIDUAL, "emp")
        household = Model("employment", HOUSEHOLD, "emp")
        self.assertEqual((labour.source_outcome, labour.window), (INDIVIDUAL, 8))
        self.assertEqual((household.source_outcome, household.window), (HOUSEHOLD, 8))
        self.assertIsNone(household.household_eligibility_field)
        gross_name = fit_effects.HOUSEHOLD_VARIANTS["gross"][1]
        diagnostic = Model("employment", gross_name, "emp")
        self.assertTrue(diagnostic.household_employment)
        self.assertEqual((diagnostic.window, diagnostic.outcome_label), (household.window, gross_name))
        for outcome in (INDIVIDUAL, HOUSEHOLD):
            baseline = Model("baseline", outcome, "")
            self.assertEqual((baseline.source_outcome, baseline.window), (outcome, 8))

    def test_shared_search_returns_nine_donors_after_excluding_carer(self):
        donors = np.arange(1., 21.)[:, None]
        selected = nearest_controls(donors, np.array([0.]), NEIGHBOUR_RECORDS)
        np.testing.assert_array_equal(selected, np.arange(9))

    def test_employment_fits_use_baseline_weights_and_observed_pre_care_years(self):
        # Two carers (one per hours group) and 12 never-carers, with a gap before onset.
        years = np.array([-9, -8, -4, -1, 0, 1])
        ids = np.repeat(np.arange(14), len(years))
        events = np.tile(years, 14)
        frame = pd.DataFrame({
            "pidp": ids, "year": 2018 + events, "reindex_year": events,
            "year_treated": 2018, "year_treat_reindex": 5, "ever_treated": ids < 2,
            "aidhrs_recoded_4": np.where(ids == 0, "50+", "0-4"),
            "employed_3": "employed", "weight_yearx": 1.,
            INDIVIDUAL: ids + 100., HOUSEHOLD: ids + 200.,
            **{key: 0. for key in fit_effects.PREDICTORS},
        })
        # Both figures must retain the follow-up after a carer stops working.
        frame.loc[(ids < 2) & (events == 1), "employed_3"] = "unemployed"
        for outcome in (INDIVIDUAL, HOUSEHOLD):
            with (
                self.subTest(outcome=outcome),
                patch.object(fit_effects, "DonorPanel", wraps=fit_effects.DonorPanel) as pool,
                patch.object(fit_effects, "fit_case", wraps=fit_effects.fit_case) as fit,
                patch.object(fit_effects, "write_fits"),
            ):
                fit_effects.fit_model(frame, Model("employment", outcome, "emp"), Path(), 2021, 0)
                self.assertEqual(fit.call_count, 2)
                expected = (set(fit_effects.PREDICTORS) - {"employed_num"}) | {outcome}
                for call in pool.call_args_list:
                    self.assertEqual(set(call.args[1]), expected)
                    self.assertNotIn("health", call.args[1])
                for call in fit.call_args_list:
                    self.assertEqual(call.args[0].shape[0], 10)
                    np.testing.assert_array_equal(call.args[1], [-8, -4, -1, 0, 1])
                    self.assertFalse(call.kwargs.get("unpenalized", False))

    def test_three_latest_interviews_and_current_interview_select_different_rows(self):
        # The carer missed survey years and stopped paid work after onset.
        cases = pd.DataFrame({
            "pidp": [1] * 5, "year": [2009, 2011, 2013, 2014, 2015],
            "reindex_year": [-3, -2, -1, 0, 1],
            "employed_3": ["employed"] * 4 + ["unemployed"],
        })
        controls = cases.assign(pidp=2, employed_3="employed")
        before, _ = employment_cohorts(cases, controls, "emp")
        current, _ = employment_cohorts(cases, controls, "emp", by_interview=True)
        self.assertEqual(before.year.tolist(), [2009, 2011, 2013, 2014, 2015])
        self.assertEqual(current.year.tolist(), [2009, 2011, 2013, 2014])

    def test_donors_are_classified_in_each_carers_three_pre_care_years(self):
        # Identical interview schedules, different onset years. The first carer's
        # follow-up is part of the second carer's employment history.
        years = np.array([2009, 2011, 2013, 2014, 2016, 2017])
        ids = np.repeat(np.arange(15), len(years))
        dates = np.tile(years, 15)
        onset = np.where(ids == 0, 2014, 2017)
        frame = pd.DataFrame({
            "pidp": ids, "year": dates, "year_treated": onset,
            "reindex_year": dates - onset, "year_treat_reindex": np.where(ids == 0, 4, 6),
            "ever_treated": ids < 2, "aidhrs_recoded_4": "20-49", "weight_yearx": 1.,
            "employed_3": "employed", INDIVIDUAL: ids + 100., HOUSEHOLD: ids + 200.,
            **{key: 0. for key in fit_effects.PREDICTORS},
        })
        # Donors 2 and 3 change at or after the first onset. Donor 4 differs
        # only in a year before the second carer's three-interview window.
        frame.loc[((ids == 2) & (dates == 2014)) | ((ids == 3) & (dates == 2016))
                  | ((ids == 4) & (dates == 2009)), "employed_3"] = "unemployed"
        # Missing at the latest interview for carer 0, but earlier for carer 1.
        frame.loc[(ids == 5) & (dates == 2013), "employed_3"] = None
        for outcome in (INDIVIDUAL, HOUSEHOLD):
            with (
                self.subTest(outcome=outcome),
                patch.object(fit_effects, "fit_case", wraps=fit_effects.fit_case) as fit,
                patch.object(fit_effects, "write_fits"),
            ):
                fit_effects.fit_model(frame, Model("employment", outcome, "emp"), Path(), 2021, 0)
                self.assertEqual(fit.call_count, 2)
                for call, expected in zip(fit.call_args_list, ([2, 3], [4, 5]), strict=True):
                    values, _, _, target = call.args[:4]
                    actual = values[1:, target, 0] - frame[outcome].iloc[0]
                    np.testing.assert_array_equal(actual, [*expected, *range(6, 13)])


class RobustnessSampleTest(unittest.TestCase):
    def samples(self, times, care):
        times = np.array(times)
        frame = pd.DataFrame({"year": 2018 + times, "treated": care})
        return set(dict(robustness_samples(frame, 2018, times[abs(times) <= 8])))

    def test_survey_weight_support_is_specific_to_each_care_duration(self):
        # Only the third carer has positive weight at -7, and care stops after three reports.
        years = np.array([-7, -6, 0, 1, 2, 3, 4])
        ids = np.repeat(np.arange(15), len(years))
        events = np.tile(years, 15)
        frame = pd.DataFrame({
            "pidp": ids, "year": 2016 + events, "year_treated": 2016, "year_treat_reindex": 3,
            "ever_treated": ids < 3, "aidhrs_recoded_4": "20-49",
            "treated": (events >= 0) & ((ids < 2) | ((ids == 2) & (events < 3))),
            "weight_yearx": np.where((events == -7) & (ids < 2), 0., 1.),
            INDIVIDUAL: 100. + ids, **{key: 0. for key in fit_effects.PREDICTORS},
        })
        with TemporaryDirectory() as tmp:
            fit_effects.fit_model(frame, Model("baseline", INDIVIDUAL, ""), Path(tmp), 2021, 0)

            def read(key, reports):
                path = Path(tmp) / "primary" / f"{key}_{INDIVIDUAL}_mhi{reports}pt.csv"
                return pd.read_csv(path, index_col=0)

            self.assertEqual(read("treats", 5).loc[-7].count(), 2)
            for key in ("w_treats", "w_synths", "w_diffs"):
                self.assertEqual(read(key, 3).loc[-7].count(), 3)
                five = read(key, 5)
                self.assertTrue(five.loc[-7].isna().all())
                self.assertEqual(five.loc[-6].count(), 2)

    def test_five_pre_care_points_allow_gaps_and_no_followup(self):
        self.assertEqual(self.samples([-8, -7, -5, -4, -2, 0], [0, 0, 0, 0, 0, 1]), {"_pre3", "_pre5"})

    def test_three_separated_pre_care_points_are_sufficient(self):
        self.assertEqual(self.samples([-7, -5, -2, 0, 1], [0, 0, 0, 1, 0]), {"_pre3"})

    def test_onset_and_interviews_outside_fit_do_not_count(self):
        self.assertEqual(self.samples([-9, -6, -1, 0, 1, 3, 4, 5], [0, 0, 0, 1, 1, 1, 1, 1]),
                         {"3pt", "5pt"})

    def test_interruption_ends_the_care_episode(self):
        self.assertEqual(self.samples([-5, -3, -2, -1, 0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 1, 1, 1, 0, 1, 1]),
                         {"_pre3", "3pt"})


class IndividualSyntheticControlTest(unittest.TestCase):
    def setUp(self):
        years = [2012, 2014, 2015, 2017]
        index = pd.MultiIndex.from_product([["age", "income"], years], names=["var", "year"])
        histories = pd.DataFrame({
            20: [42, 44, 45, 47, 9, 13, 17, 22],
            11: [36, 38, 39, 41, 1, 6, 6, 5],
            33: [50, 52, 53, 55, 11, 14, 15, 11],
            44: [41, 43, 44, 46, 14, 18, 19, 30],
        }, index=index, dtype=float)
        weights = pd.DataFrame({"weight_yearx": [1.0, 1.5, 2.0, 2.5]}, index=years)
        self.sample = {"data": histories, "weight": weights, "treat_id": 20,
                       "treat_time": 2015, "target_var": "income"}

    def test_daniels_weights_and_donor_resamples(self):
        # The archived code used np.random.seed(2021) for this comparison.
        # Check both trajectories and the variance across its 50 donor refits.
        expected = {
            False: ([8.98370644, 13.01434255, 13.69507993, 16.53453085],
                    [1.88776004, 1.56060899, 1.78888469, 29.92151254]),
            True: ([9.01103874, 13.04188586, 13.72429194, 16.61196308],
                   [4.96240101, 4.83745643, 5.47008045, 44.05615425]),
        }
        for penalized, (trajectory, variance) in expected.items():
            with self.subTest(penalized=penalized):
                fit = sc(self.sample, penalized=penalized, rng=np.random.RandomState(2021))
                self.assertEqual(fit["synth"].index.tolist(), [-3, -1, 0, 2])
                np.testing.assert_allclose(fit["synth"], trajectory, rtol=0, atol=1e-5)
                np.testing.assert_allclose(fit["boots_var"], variance, rtol=0, atol=1e-5)

    def test_constant_predictor_and_placebos(self):
        self.sample["data"].loc["age", :] = 40.0
        fit = sc(self.sample, penalized=True, placebo=True, rng=np.random.RandomState(2021))
        np.testing.assert_allclose(fit["w_diff"], [1/3, 0.5, 22/3, 50/3], rtol=0, atol=1e-12)
        np.testing.assert_allclose(fit["placebos"], 0, rtol=0, atol=1e-12)

    def test_seeded_batch_uses_the_paper_draws(self):
        result = isc([self.sample], penalized=True, reduction=True, k_n=10, seed=2021)
        rng = np.random.default_rng(np.random.SeedSequence([2021, self.sample["treat_id"]]))
        case = sc(self.sample, penalized=True, reduction=True, k_n=10, rng=rng)
        pd.testing.assert_series_equal(result["boots_vars"][0], case["boots_var"])

    def test_missing_outcomes_at_observed_interviews(self):
        # Daniel's public entry point also accepts manually constructed donor panels.
        self.sample["data"].loc[("income", 2015), 20] = np.nan
        self.sample["data"].loc[("income", 2017), 11] = np.nan
        fit = sc(self.sample, penalized=True, lambda_=0.25, placebo=True, rng=np.random.RandomState(2021))
        np.testing.assert_allclose(fit["diff"].loc[[0, 2]], [np.nan, 5.01538328], rtol=0, atol=1e-5)
        np.testing.assert_allclose(fit["boots_var"].loc[[0, 2]], [np.nan, 56.09824206], rtol=0, atol=1e-5)
        np.testing.assert_allclose(fit["placebos"].loc[[0, 2]], [26.66666667, 1.67948606], rtol=0, atol=1e-5)
