"""Tests of the NN1 integration: artifact loading, exact-judge alignment with the
partner's recorded official metrics, warm-start GA fairness and the comparison
script smoke run.

These tests require the partner folder (read-only); they are skipped when it is
absent so that the rest of the pipeline stays runnable anywhere.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config
from optimization.load_nn1 import (
    discover_sizes,
    load_base,
    load_matrix,
    load_matrix_metrics,
    load_nn1_model,
    load_refined_matrix,
    load_reference_dmax,
    load_sequences,
    nn1_inference_codes,
    partner_dir,
    warmstart_population_1d,
    warmstart_population_2d,
)
from optimization.local_refine import refine_1d
from optimization.optimizers import genetic_algorithm_exact
from physics.exact_judge import (
    ExactJudge1D,
    ExactJudge2D,
    penalized_dmax,
)
from physics.reference_codes import rudin_shapiro_1d, rudin_shapiro_2d

try:
    partner_dir()
    HAS_PARTNER = True
except Exception:
    HAS_PARTNER = False

pytestmark = pytest.mark.skipif(not HAS_PARTNER, reason="partner artifacts folder absent")


# ---------------------------------------------------------------------------
# Loading of the partner's NN1 artifacts
# ---------------------------------------------------------------------------
class TestNN1Loading:
    def test_discover_sizes(self) -> None:
        sizes = discover_sizes()
        assert {16, 32, 50, 64, 100, 128}.issubset(set(sizes))

    def test_sequences_are_binary_with_recorded_dmax(self) -> None:
        for n in (16, 32, 50, 64, 100, 128):
            seqs = load_sequences(n=n)
            assert len(seqs.bits) >= 1
            assert seqs.bits.shape[1] == n
            assert np.isin(seqs.bits, (0, 1)).all()
            assert len(seqs.dmax_officielle) == len(seqs.bits)
            assert np.isfinite(seqs.dmax_officielle).all()

    def test_matrices_shapes_and_recorded_metrics(self) -> None:
        for n in (16, 32, 50, 64, 100, 128):
            B = load_matrix(n=n)
            assert B.shape == (n, n)
            assert np.isin(B, (0, 1)).all()
            rec = load_matrix_metrics(n=n)
            assert {"directivity_max_db", "peak_reduction_db", "eta_vis"} <= set(rec)

    def test_refined_matrix_and_config(self) -> None:
        B, cfg = load_refined_matrix()
        assert B.shape == (100, 100)
        assert np.isin(B, (0, 1)).all()
        c = cfg["configuration"]
        assert (c["NX"], c["NY"]) == (100, 100)
        assert cfg["meilleure"]["metriques"]["directivity_max_db"] == pytest.approx(
            6.772090341153531, abs=1e-6
        )

    def test_base_dataset(self) -> None:
        ds = load_base(n=16)
        assert ds.bits.shape[1] == 16
        assert np.isin(ds.bits, (0, 1)).all()
        assert ds.p_db.shape[0] == len(ds.bits)
        assert ds.p_db.min() >= -40.0 - 1e-6 and ds.p_db.max() <= 0.0 + 1e-6

    def test_nn1_model_load_and_inference(self) -> None:
        pytest.importorskip("torch")
        loaded = load_nn1_model(n=16)
        assert loaded is not None
        model, in_dim, out_dim = loaded
        assert out_dim == 16 and in_dim in (128, 256)
        codes = nn1_inference_codes(n=16, k=3)
        assert codes.shape == (3, 16)
        assert np.isin(codes, (0, 1)).all()


# ---------------------------------------------------------------------------
# Exact judge: physical sanity + alignment with the recorded official metrics
# ---------------------------------------------------------------------------
class TestExactJudgePhysics:
    def test_pec_1d_has_zero_peak_reduction_and_full_eta(self) -> None:
        j = ExactJudge1D(32)
        m = j.evaluate(np.zeros((1, 32), dtype=np.uint8))
        assert float(m.peak_reduction_db[0]) == pytest.approx(0.0, abs=1e-9)
        assert float(m.eta_vis[0]) == pytest.approx(1.0, abs=1e-9)

    def test_checkerboard_trap_is_penalized(self) -> None:
        # dx < lambda/2: the alternating pattern sends its energy into grating
        # lobes outside the visible disc -> eta_vis collapses below the threshold.
        j = ExactJudge2D(32, 32, dx_tilde=0.45, dy_tilde=0.45)
        chk = ((np.add.outer(np.arange(32), np.arange(32))) % 2).astype(np.uint8)
        m = j.evaluate(chk[None, :, :])
        assert float(m.eta_vis[0]) < j.seuil_eta
        score = penalized_dmax(np.array([float(m.dmax_db[0])]),
                               np.array([float(m.eta_vis[0])]), j.seuil_eta)
        assert float(score[0]) > float(m.dmax_db[0])

    def test_parseval_total_power_matches_grid_sum(self) -> None:
        rng = np.random.default_rng(0)
        j = ExactJudge2D(16, 16)
        bits = rng.integers(0, 2, size=(3, 16, 16)).astype(np.uint8)
        P = j.power(bits)
        assert np.allclose(P.sum(axis=(-2, -1)), j.total_power, rtol=1e-9)

    def test_2d_chunked_evaluation_preserves_batch_shape(self) -> None:
        j = ExactJudge2D(16, 16)
        batch = np.zeros((3, 16, 16), dtype=np.uint8)
        batched = j.evaluate_chunked(batch, chunk=2)
        single = j.evaluate_chunked(batch[0], chunk=2)
        assert batched.dmax_db.shape == (3,)
        assert single.dmax_db.shape == (1,)
        assert np.allclose(batched.dmax_db, single.dmax_db[0])


class TestExactJudgeAlignment:
    """Our re-implemented judge vs the partner's recorded official metrics."""

    def test_rs_1d_dmax_matches_official(self) -> None:
        refs = load_reference_dmax()
        for n in (16, 32, 64, 128):
            j = ExactJudge1D(n)
            m = j.evaluate(rudin_shapiro_1d(n)[None, :])
            assert float(m.dmax_db[0]) == pytest.approx(
                refs[n]["Rudin-Shapiro"], abs=0.05
            ), f"N={n}"

    def test_rs2d_matches_official_golay_rs(self) -> None:
        refs = load_reference_dmax()
        for n in (16, 32, 64, 128):
            j = ExactJudge2D(n, n)
            m = j.evaluate(rudin_shapiro_2d(n, n)[None, :, :])
            recorded = refs[n].get("Golay-RS 2D separable")
            if recorded is None:  # not stored for this size
                continue
            assert float(m.dmax_db[0]) == pytest.approx(recorded, abs=0.05), f"N={n}"

    def test_partner_matrix_metrics_match_official_2d(self) -> None:
        for n in (16, 50):
            B = load_matrix(n=n)
            rec = load_matrix_metrics(n=n)
            j = ExactJudge2D(n, n)
            m = j.evaluate(B[None, :, :])
            assert float(m.dmax_db[0]) == pytest.approx(rec["directivity_max_db"], abs=0.05)
            assert float(m.peak_reduction_db[0]) == pytest.approx(
                rec["peak_reduction_db"], abs=0.05
            )
            assert float(m.eta_vis[0]) == pytest.approx(rec["eta_vis"], abs=1e-2)

    def test_refined_100_matrix_metrics_match_official(self) -> None:
        B, cfg = load_refined_matrix()
        c = cfg["configuration"]
        j = ExactJudge2D(
            int(c["NX"]), int(c["NY"]),
            dx_tilde=float(c["dx_sur_lambda"]), dy_tilde=float(c["dy_sur_lambda"]),
            theta_inc_deg=float(c["theta_inc_deg"]), phi_inc_deg=float(c["phi_inc_deg"]),
        )
        m = j.evaluate(B[None, :, :])
        rec = cfg["meilleure"]["metriques"]
        assert float(m.dmax_db[0]) == pytest.approx(rec["directivity_max_db"], abs=0.05)
        assert float(m.peak_reduction_db[0]) == pytest.approx(
            rec["peak_reduction_db"], abs=0.05
        )
        assert float(m.eta_vis[0]) == pytest.approx(rec["eta_vis"], abs=1e-2)


# ---------------------------------------------------------------------------
# Warm-start GA: fairness and improvement
# ---------------------------------------------------------------------------
class TestWarmstartGA:
    def test_warmstart_populations_content(self) -> None:
        pop1, names1 = warmstart_population_1d(n=16, pop=8, nn1_codes=2, seed=0)
        assert pop1.shape == (8, 16)
        assert np.isin(pop1, (0, 1)).all()
        assert len(names1) >= 2  # at least one NN1 sequence and Rudin-Shapiro
        pop2, names2 = warmstart_population_2d(n=16, pop=8, seed=0)
        assert pop2.shape == (8, 16, 16)
        assert np.isin(pop2, (0, 1)).all()
        assert len(names2) >= 2

    def test_random_and_warmstart_share_the_same_budget(self) -> None:
        cfg = Config.create("1D", 16, seed=42)
        judge = ExactJudge1D(16)
        res_rand = genetic_algorithm_exact(cfg, judge, rng=np.random.default_rng(1),
                                           pop_size=8, gens=3)
        init, _ = warmstart_population_1d(n=16, pop=8, nn1_codes=2, seed=42)
        res_nn1 = genetic_algorithm_exact(cfg, judge, rng=np.random.default_rng(1),
                                          init_population=init, pop_size=8, gens=3)
        assert res_rand.physics_evals == res_nn1.physics_evals == 8 * (3 + 1)
        assert len(res_rand.history_dmax) == len(res_nn1.history_dmax) == 4
        # The warm start never ends worse than the random start (elitism).
        assert res_nn1.dmax_db <= res_rand.dmax_db + 1e-9
        assert np.isin(res_nn1.best_bits, (0, 1)).all()

    def test_local_refine_never_degrades_the_score(self) -> None:
        cfg = Config.create("1D", 32, seed=42)
        judge = ExactJudge1D(32)
        bits = rudin_shapiro_1d(32)
        before = float(judge.score(bits[None, :])[0])
        new_bits, metrics, evals = refine_1d(bits, judge, iterations=10,
                                              rng=np.random.default_rng(0))
        after = float(judge.score(new_bits[None, :])[0])
        assert after <= before + 1e-9
        assert np.isin(new_bits, (0, 1)).all()
        assert evals > 0
        assert metrics["eta_vis"] >= judge.seuil_eta


# ---------------------------------------------------------------------------
# Comparison script end-to-end (smoke run on N=16)
# ---------------------------------------------------------------------------
class TestCompareScript:
    def test_quick_run_writes_json_csv_and_figures(self, tmp_path) -> None:
        import compare_ga_nn1 as cmp

        out = tmp_path / "out"
        payload = cmp.run_comparison(
            sizes_1d=[16], sizes_2d=[],
            pop_1d=8, gens_1d=2, pop_2d=8, gens_2d=1,
            refine_iters_1d=3, refine_iters_2d=3, refine_cand_2d=8,
            seed=42, do_2d=False, do_refine=True, nn1_inf=2,
            out_dir=str(out),
        )
        assert (out / "comparison_ga_vs_nn1.json").exists()
        assert (out / "comparison_ga_vs_nn1.csv").exists()
        assert (out / "figures").exists()
        rows = payload["results"]
        methods = {r["method"] for r in rows}
        assert {
            cmp.METHOD_RANDOM, cmp.METHOD_NN1,
            cmp.METHOD_RANDOM_REFINED, cmp.METHOD_NN1_REFINED,
            cmp.REF_RS, cmp.CTX_NN1_SEQ,
        } <= methods
        for r in rows:
            assert {"Dmax_db", "PeakRed_db", "eta_vis", "physics_evals", "elapsed_s"} <= set(r)
            assert r["feasible"] in (True, False)
        with open(out / "comparison_ga_vs_nn1.csv", encoding="utf-8") as f:
            assert f.readline().startswith("dimension")
        json.dumps(payload)  # payload must be JSON-serializable as stored
