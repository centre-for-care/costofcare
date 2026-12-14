"""Regression cases from Daniel Valdenegro's sc at project commit 396536b."""
import unittest

import numpy as np
import pandas as pd

from src.stage_3_synthetic_controls.isc_lib import isc, sc
from src.stage_3_synthetic_controls.fit_effects import (
    HOUSEHOLD, INDIVIDUAL, Model, employment_cohorts, robustness_samples,
)


class EmploymentSampleTest(unittest.TestCase):
    def test_each_onset_has_its_own_pre_care_window(self):
        employed = "employed"
        other = "self-employed"
        rows = []

        def history(person, onset, statuses):
            rows.extend((person, onset, year, status) for year, status in enumerate(statuses, 2010))

        history(1, 2013, [employed, employed, employed, other, other])
        history(2, 2014, [other, employed, employed, employed, other])
        history(3, 2014, [employed, None, employed, employed, employed])
        history(4, 2014, [employed, employed, other, employed, employed])
        history(5, 2014, [employed] * 5)
        history(6, None, [employed, employed, employed, other, other])
        history(7, None, [other, employed, employed, employed, other])
        history(8, None, [employed, None, employed, employed, employed])
        panel = pd.DataFrame(rows, columns=["pidp", "year_treated", "year", "employed_3"])
        # Person 5 has three earlier observations but missed event year -2.
        panel = panel.loc[~(panel.pidp.eq(5) & panel.year.eq(2012))]
        groups = list(employment_cohorts(panel[panel.pidp <= 5], panel[panel.pidp > 5], "emp"))
        self.assertEqual(len(groups), 2)
        for (carers, donors), (carer, donor) in zip(groups, [(1, 6), (2, 7)], strict=True):
            self.assertEqual(carers.pidp.tolist(), [carer] * 5)
            self.assertEqual(donors.pidp.tolist(), [donor] * 5)

    def test_employment_models_use_baseline_income_fields(self):
        for field in (INDIVIDUAL, HOUSEHOLD):
            model = Model("employment", field, "emp")
            self.assertEqual(model.source_outcome, Model("baseline", field, "").source_outcome)
            self.assertEqual(model.outcome_label, field)
            self.assertIsNone(model.household_eligibility_field)
            self.assertEqual(model.window, 8)


class RobustnessSampleTest(unittest.TestCase):
    def samples(self, times, care):
        times = np.array(times)
        frame = pd.DataFrame({"year": 2018 + times, "treated": care})
        return set(dict(robustness_samples(frame, 2018, times[abs(times) <= 8])))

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
