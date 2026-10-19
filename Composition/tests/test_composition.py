"""
Unit tests of the composition stages.

Run from Composition with: python -m unittest discover -s tests -v
The tests on the chain stages use synthetic inputs; the tests on the methods
and on the split load the Rare_Events class (the smallest ESA class with
every chain stage) and draw a few windows only.
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import bs_common as B  # noqa: E402
import tc_core as T  # noqa: E402

N_WIN = 12


def zero_texture():
    tex = {k: 0.0 for k in T.TEX_KEYS + T.IMP_KEYS}
    tex["lam_up"] = tex["lam_dn"] = 1.0
    return tex


class SlowComposite(unittest.TestCase):

    def test_sides_follow_lines(self):
        seg = np.linspace(0.2, 0.8, 250)
        y = T.compose_slow(seg, 1000, 8999, (0.1, 1e-5, 0.9, -2e-5), B.L)
        self.assertEqual(len(y), B.L)
        self.assertAlmostEqual(y[0], 0.1)
        self.assertAlmostEqual(y[999], 0.1 + 1e-5 * 999)
        self.assertAlmostEqual(y[9000], 0.9)
        self.assertAlmostEqual(y[-1], 0.9 - 2e-5 * 999)

    def test_nan_level_holds_interval_edge(self):
        seg = np.linspace(0.3, 0.6, 250)
        y = T.compose_slow(seg, 500, 9499, (np.nan, 0.0, np.nan, 0.0), B.L)
        np.testing.assert_allclose(y[:500], y[500])
        np.testing.assert_allclose(y[9500:], y[9499])

    def test_segment_stretch_endpoints(self):
        seg = np.linspace(0.0, 1.0, 250)
        s = T.segment_slow(seg, 7000)
        self.assertEqual(len(s), 7000)
        self.assertAlmostEqual(s[0], 0.0, places=6)
        self.assertAlmostEqual(s[-1], 1.0, places=6)

    def test_constant_segment(self):
        np.testing.assert_allclose(T.segment_slow(np.full(250, 0.4), 5000), 0.4)

    def test_isolated_excursion_kept(self):
        seg = np.full(250, 0.5)
        seg[120] = 1.0
        self.assertAlmostEqual(T.segment_slow(seg, 250).max(), 1.0)


class EdgeContinuity(unittest.TestCase):
    """A one-sample glitch on the first segment sample must stay one sample long after the stretch."""

    def setUp(self):
        import exp22_edges as X
        self.X = X
        rng = np.random.default_rng(0)
        self.seg = 0.6 + 0.01 * rng.standard_normal(250)
        self.seg[0] = 0.0

    def test_original_stretch_spreads_edge_glitch(self):
        s = T.segment_slow(self.seg, 10000)
        self.assertLess(np.median(s[:20]), 0.3)

    def test_spike_preserving_stretch(self):
        s = self.X.segment_slow_sp(self.seg, 10000)
        self.assertAlmostEqual(s[0], 0.0)
        self.assertGreater(s[1:40].min(), 0.5)
        self.assertAlmostEqual(np.median(s[:20]), 0.6, delta=0.03)

    def test_step_measure(self):
        x = np.r_[np.full(100, 0.2), np.full(9800, 0.2), np.full(100, 0.2)]
        x[100:9900] += 0.5
        jl, jr = self.X.edge_jumps(x, 100, 9899)
        self.assertAlmostEqual(jl, 0.5)
        self.assertAlmostEqual(jr, 0.5)


class Chain(unittest.TestCase):

    def test_zero_texture_identity(self):
        slow = np.linspace(0.0, 1.0, 1000)
        tex = zero_texture()
        tex["q"] = 0.0
        np.testing.assert_allclose(T.apply_texture(slow, tex, np.random.default_rng(0)), slow)

    def test_ar1_moments(self):
        y = T.ar1(200000, 0.8, np.random.default_rng(1))
        self.assertAlmostEqual(y.std(), 1.0, delta=0.03)
        self.assertAlmostEqual(np.corrcoef(y[:-1], y[1:])[0, 1], 0.8, delta=0.01)

    def test_quantizer_grid(self):
        tex = zero_texture()
        tex["q"] = 0.05
        y = T.apply_texture(np.linspace(0, 1, 1000), tex, np.random.default_rng(2))
        steps = np.diff(np.unique(np.round(y, 9)))
        np.testing.assert_allclose(steps, 0.05, atol=1e-6)

    def test_no_toggles_without_onsets(self):
        self.assertEqual(T.toggles(1000, 0.0, 5.0, np.random.default_rng(0)).sum(), 0.0)

    def test_levinson_round_trip(self):
        import exp17_chaingen as G
        a_true = np.array([0.6, -0.2, 0.1])
        y = G.lfilter([1.0], np.r_[1.0, -a_true], np.random.default_rng(3).standard_normal(400000))
        gamma = np.array([y[:len(y) - h] @ y[h:] / (len(y) - h) for h in range(4)])
        kappa, a = G.levinson(gamma)
        np.testing.assert_allclose(a, a_true, atol=0.01)
        np.testing.assert_allclose(G.step_up(kappa), a, atol=1e-12)

    def test_resampled_noise(self):
        import exp10_noise as NZ
        rng = np.random.default_rng(4)
        runs = [rng.standard_normal(700), rng.standard_normal(450)]
        z = NZ.resampled_noise(runs, B.L, rng)
        self.assertEqual(len(z), B.L)
        self.assertAlmostEqual(z[:NZ.BLOCK].mean(), 0.0, places=12)


class Normalization(unittest.TestCase):

    def test_range(self):
        import tc_eval as E
        rng = np.random.default_rng(5)
        for ptp in (0.3, 1.0):
            z = E.normalize(rng.standard_normal(B.L) * 3 + 2, pd.Series({"ptp": ptp}))
            self.assertAlmostEqual(float(z.min()), 0.0, places=6)
            self.assertAlmostEqual(float(z.max()), ptp, places=5)


class Methods(unittest.TestCase):
    """Synthetic windows of every compared ESA method: finite, in [0, 1], reproducible."""

    @classmethod
    def setUpClass(cls):
        import bs_config as C
        import bs_registry as R
        import exp22_edges  # noqa: F401  (registers the edge variants)
        import tc_eval as E
        cls.E, cls.R, cls.cfg = E, R, C.Config()
        with C.applied(cls.cfg):
            cls.ctx = R.context("Rare_Events")
        cls.pick, cls.allowed = R.split(cls.ctx, 0, cls.cfg)

    def check(self, fn):
        a = fn(self.ctx, 0, N_WIN, self.allowed)
        b = fn(self.ctx, 0, N_WIN, self.allowed)
        self.assertEqual(a.shape, (N_WIN, B.L))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreaterEqual(float(a.min()), -1e-6)
        self.assertLessEqual(float(a.max()), 1.0 + 1e-6)
        np.testing.assert_array_equal(a, b)
        return a

    def test_registry(self):
        for name, m in self.R.REGISTRY.items():
            if m.source == "ESA" and m.role != "diagnostic":
                with self.subTest(method=name):
                    self.check(m.fn())

    def test_edge_variants(self):
        for name in ("TCSnsp", "TCSna"):
            with self.subTest(method=name):
                self.check(self.E.METHODS[name])

    def test_anchoring_keeps_interval(self):
        import exp10_noise as NZ
        import exp22_edges as X
        a, iv = NZ.method(self.ctx, 0, N_WIN, self.allowed, NZ.MODES["TCSn"], return_iv=True)
        b, iv_b = X.METHODS["TCSna"](self.ctx, 0, N_WIN, self.allowed, return_iv=True)
        np.testing.assert_array_equal(iv, iv_b)

    def test_anchored_steps_small(self):
        import exp22_edges as X
        w, iv = X.METHODS["TCSna0"](self.ctx, 0, N_WIN, self.allowed, return_iv=True)
        st = np.concatenate([X.steps(w[i].astype(float), *iv[i]) for i in range(N_WIN)])
        self.assertLess(np.median(st), 0.05)


class Split(unittest.TestCase):

    def test_disjoint(self):
        import bs_config as C
        import bs_registry as R
        ctx = R.context("Rare_Events")
        ch = ctx.meta.channel.values
        for s in (0, 1):
            pick, allowed = R.split(ctx, s, C.Config())
            self.assertFalse(allowed[pick].any())
            pick, allowed = R.split(ctx, s, C.Config(split="channel"))
            self.assertFalse(set(ch[pick]) & set(ch[allowed]))


if __name__ == "__main__":
    unittest.main()
