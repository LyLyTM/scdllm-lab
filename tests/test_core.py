import unittest

import numpy as np

from scdllm_lab.core import (
    Config,
    beta_at,
    calibration_bins,
    implied_passes,
    sigma_at,
    simulate,
    state_moments,
)

SMALL = dict(n_blocks=120)


class TestMoments(unittest.TestCase):
    def test_maturity_increases_to_one(self):
        mats = [state_moments(Config(), t)[0] for t in range(30)]
        self.assertTrue(all(b > a for a, b in zip(mats, mats[1:])))
        self.assertAlmostEqual(mats[-1], 1.0, places=3)

    def test_variance_recurrence(self):
        cfg = Config()
        _, v0 = state_moments(cfg, 0)
        self.assertAlmostEqual(v0, sigma_at(cfg, 0) ** 2)
        _, v1 = state_moments(cfg, 1)
        expect = (1 - cfg.alpha) ** 2 * v0 + sigma_at(cfg, 1) ** 2
        self.assertAlmostEqual(v1, expect)

    def test_beta_grows_as_noise_decays(self):
        cfg = Config()
        self.assertGreater(beta_at(cfg, 10), beta_at(cfg, 0))

    def test_sigma_schedules(self):
        self.assertEqual(sigma_at(Config(sigma_schedule="const"), 5),
                         Config().sigma)
        self.assertLess(sigma_at(Config(sigma_schedule="decay"), 5),
                        Config().sigma)
        self.assertGreater(sigma_at(Config(sigma_schedule="grow"), 5),
                           Config().sigma)
        with self.assertRaises(ValueError):
            sigma_at(Config(sigma_schedule="bogus"), 0)


class TestPolicies(unittest.TestCase):
    def test_all_policies_commit_everything(self):
        for pol in ("semi", "remask", "fixed_k", "all_end", "ar"):
            r = simulate(Config(**SMALL), pol)
            self.assertTrue((r.commit_step >= 0).all(), pol)
            self.assertTrue(0.0 <= r.accuracy <= 1.0, pol)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            simulate(Config(**SMALL), "bogus")

    def test_ar_passes_equal_block(self):
        r = simulate(Config(**SMALL, block=8), "ar")
        self.assertEqual(r.passes, 8)
        self.assertEqual(r.tokens_per_pass, 1.0)

    def test_fixed_k_passes(self):
        r = simulate(Config(**SMALL, block=16, fixed_k=4), "fixed_k")
        self.assertEqual(r.passes, 4)

    def test_all_end_passes(self):
        r = simulate(Config(**SMALL, all_end_steps=6), "all_end")
        self.assertEqual(r.passes, 6)

    def test_higher_tau_more_passes_better_accuracy(self):
        lo = simulate(Config(**SMALL, tau=0.5))
        hi = simulate(Config(**SMALL, tau=0.95))
        self.assertGreater(hi.passes, lo.passes)
        self.assertGreater(hi.accuracy, lo.accuracy)

    def test_tokens_per_pass_identity(self):
        r = simulate(Config(**SMALL, block=16))
        self.assertAlmostEqual(r.tokens_per_pass, 16 / r.passes)

    def test_deterministic_same_seed(self):
        a = simulate(Config(**SMALL))
        b = simulate(Config(**SMALL))
        self.assertEqual(a.accuracy, b.accuracy)
        self.assertTrue(np.array_equal(a.commit_step, b.commit_step))

    def test_revise_not_worse(self):
        plain = simulate(Config(**SMALL, tau=0.7))
        rev = simulate(Config(**SMALL, tau=0.7, revise=True))
        self.assertGreaterEqual(rev.accuracy, plain.accuracy)
        self.assertAlmostEqual(rev.passes, plain.passes, delta=1.0)

    def test_self_reinforcement_hurts(self):
        plain = simulate(Config(**SMALL, lam=0.0))
        lam = simulate(Config(**SMALL, lam=0.6))
        self.assertLess(lam.accuracy, plain.accuracy)

    def test_heterogeneity_breaks_calibration(self):
        homo = simulate(Config(**SMALL, difficulty_spread=0.0))
        hetero = simulate(Config(**SMALL, difficulty_spread=1.2))
        gap_homo = homo.actual_err - homo.predicted_err
        gap_hetero = hetero.actual_err - hetero.predicted_err
        self.assertGreater(gap_hetero, gap_homo + 0.1)

    def test_bigger_block_more_tokens_per_pass(self):
        small = simulate(Config(**SMALL, block=4))
        big = simulate(Config(**SMALL, block=64))
        self.assertGreater(big.tokens_per_pass, small.tokens_per_pass)
        self.assertGreater(big.passes, small.passes)

    def test_growing_noise_forces_commits(self):
        r = simulate(Config(**SMALL, sigma_schedule="grow"))
        self.assertGreater(r.forced_frac, 0.5)

    def test_ltr_serializes(self):
        conf = simulate(Config(**SMALL, order="conf"))
        ltr = simulate(Config(**SMALL, order="ltr"))
        self.assertGreater(ltr.passes, conf.passes)


class TestHelpers(unittest.TestCase):
    def test_calibration_bins_cover_commits(self):
        r = simulate(Config(**SMALL))
        bins = calibration_bins(r)
        self.assertEqual(sum(b[2] for b in bins), r.commit_conf.size)

    def test_implied_passes(self):
        self.assertAlmostEqual(implied_passes(16, 1.6), 10.0)
        self.assertAlmostEqual(implied_passes(16, 1.0), 16.0)


if __name__ == "__main__":
    unittest.main()
