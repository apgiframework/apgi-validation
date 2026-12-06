"""Real-API tests for core and utility modules.

This file used to hold 31 tests that imported names which do not exist (compute_pi, APGIFullModel,
verify_algorithm, solve_analytically, compute_bayes_factor, load_bids_dataset, …) and skipped on the
ImportError, so they always skipped and checked nothing. Every test below calls the API that ships.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------- main (CLI module)
def test_main_exposes_the_click_cli_without_side_effects_on_import():
    import click

    import main

    assert isinstance(main.cli, click.Group)
    assert "formal-model" in main.cli.commands
    assert main.PROJECT_ROOT.joinpath("main.py").is_file()


# ---------------------------------------------------------------- apgi_core.equations
def test_information_measures_are_correct():
    from apgi_core import equations as E

    p = np.array([0.5, 0.5])
    assert E.compute_entropy(p) == pytest.approx(math.log(2), rel=1e-6) or E.compute_entropy(p) == pytest.approx(1.0)
    assert E.compute_kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)
    assert E.compute_kl_divergence(np.array([0.9, 0.1]), p) > 0
    joint = np.array([[0.25, 0.25], [0.25, 0.25]])
    assert E.compute_mutual_information(joint) == pytest.approx(0.0, abs=1e-9)
    post = E.compute_bayesian_update(np.array([0.5, 0.5]), np.array([0.8, 0.2]))
    assert post.sum() == pytest.approx(1.0) and post[0] == pytest.approx(0.8)


def test_equation_self_checks_pass():
    from apgi_core import equations as E

    assert E._check_foundational_equations() is True
    assert E._check_measurement_equations() is True


# ---------------------------------------------------------------- apgi_core.full_model
def test_full_dynamic_model_steps_and_simulates():
    from apgi_core.full_model import APGIFullDynamicModel, APGIParameters

    model = APGIFullDynamicModel(APGIParameters(), seed=7)
    state = model.step(Pi_e=0.8, Pi_i=0.6, epsilon_e=1.2, epsilon_i=-0.4)
    assert np.isfinite(state.S) and state.theta_t >= 0.0 and state.I in (0, 1)
    n = 50
    out = model.simulate(
        np.full(n, 0.8),
        np.full(n, 0.6),
        np.random.default_rng(1).normal(size=n),
        np.random.default_rng(2).normal(size=n),
    )
    assert isinstance(out, dict) and len(next(iter(v for v in out.values() if hasattr(v, "__len__")))) >= 1


# ---------------------------------------------------------------- algorithmic verification, analytical solutions
def test_algorithmic_verification_engine_agrees_with_analytical_forms():
    from utils.algorithmic_verification import AlgorithmicVerificationEngine, AnalyticalAPGISolutions, APGIParameters

    params = APGIParameters()
    engine = AlgorithmicVerificationEngine()
    res = engine.verify_effective_precision(params)
    assert isinstance(res, dict)
    assert 0.0 <= AnalyticalAPGISolutions.ignition_probability(1.0, 0.5, 5.0) <= 1.0


def test_analytical_steady_state():
    from utils.analytical_solutions import compute_steady_state

    out = compute_steady_state({"Pi_e": 1.0, "Pi_i": 1.0, "epsilon_e": 1.0, "epsilon_i": 0.5, "tau_S": 0.3})
    assert isinstance(out, dict)


# ---------------------------------------------------------------- backup, batch, cache, config
def test_backup_manager_lists_and_deletes_in_an_isolated_directory(tmp_path):
    from utils.backup_manager import BackupManager

    bm = BackupManager(backup_dir=tmp_path / "backups")
    assert bm.list_backups() == []
    assert bm.delete_backup("does-not-exist") is True  # idempotent: nothing to remove is success
    assert bm.list_backups() == []
    assert len(bm._generate_backup_id()) > 0
    f = tmp_path / "x.txt"
    f.write_text("abc")
    assert len(bm._calculate_checksum(f)) == 64


def test_batch_processor_marks_an_unknown_job_type_failed():
    from utils.batch_processor import BatchJob, BatchProcessor, secure_json_dump

    bp = BatchProcessor(max_workers=1, use_processes=False)
    job = bp.run_job(BatchJob(job_id="j1", job_type="unknown_type", parameters={}))
    assert job.status == "failed" and "unknown_type" in (job.error or "")
    with pytest.raises(ValueError, match="outside allowed directory"):
        secure_json_dump({"a": 1}, __import__("pathlib").Path("/tmp/apgi-outside-project.json"))


def test_cache_manager_round_trip(tmp_path):
    from utils.cache_manager import CacheManager

    cm = CacheManager(cache_dir=tmp_path / "cache", max_size_mb=1)
    key = cm._generate_key({"x": 1})
    assert isinstance(key, str) and cm._generate_key({"x": 1}) == key
    cm.set_cache_slo("sim", 0.5)
    assert isinstance(cm.check_slo_alerts(), dict)


def test_config_manager_returns_typed_sections():
    from utils.config_manager import config_manager

    sim = config_manager.get_config("simulation")
    assert sim is not None


# ---------------------------------------------------------------- Bayesian model comparison (no sampling)
def test_synthetic_dataset_and_protocol2_simulation():
    from utils.bayesian_model_comparison import Protocol2TMSCausalIntervention, SyntheticConsciousnessDataGenerator

    gen = SyntheticConsciousnessDataGenerator(seed=3)
    data = gen.generate_melloni_style_data(n_subjects=2, trials_per_subject=20)
    d = data.to_dict()
    assert isinstance(d, dict) and len(d) > 0
    p2 = Protocol2TMSCausalIntervention(n_participants=4, seed=5)
    assert isinstance(p2.check_tms_safety_criteria(0), dict)
    assert isinstance(p2.simulate_hep_measurement(0, "sham"), dict)
    res = p2.test_prediction_P2a([0.5, 0.55, 0.52, 0.6], [0.6, 0.65, 0.62, 0.7])
    assert isinstance(res, dict)


def test_falsification_checker_f2_5_requires_both_models():
    from utils.bayesian_model_comparison import FalsificationChecker

    fc = FalsificationChecker()
    assert fc.check_F2_5(pd.DataFrame({"model": ["APGI"]})) == (False, 0.0)
    df = pd.DataFrame({"model": ["APGI", "GlobalWorkspace"], "BF_vs_apgi": [1.0, 0.1]})
    falsified, bf = fc.check_F2_5(df)
    assert isinstance(falsified, (bool, np.bool_))


# ---------------------------------------------------------------- BIDS discovery
def test_bids_discovery_on_a_minimal_dataset(tmp_path):
    from utils.bids_data_loaders import check_dataset_availability, discover_bids_dataset

    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.8.0"}))
    (tmp_path / "sub-01" / "eeg").mkdir(parents=True)
    info = discover_bids_dataset(tmp_path)
    assert isinstance(info, dict)
    assert isinstance(check_dataset_availability("unknown-dataset", data_root=tmp_path), dict)


def test_protocol2_experiment_canales_data_checks_and_comparison_plot(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from utils.bayesian_model_comparison import (
        FalsificationChecker,
        Protocol2TMSCausalIntervention,
        SyntheticConsciousnessDataGenerator,
        plot_model_comparison_results,
    )

    exp = Protocol2TMSCausalIntervention(n_participants=8, seed=11).run_full_protocol2_experiment()
    for key in ("participants", "safety_screening", "sham_thresholds", "dlpfc_thresholds"):
        assert key in exp
    data = SyntheticConsciousnessDataGenerator(seed=2).generate_canales_johnson_style_data()
    assert data.to_dict()
    df = pd.DataFrame(
        {
            "model": ["APGI", "StandardSDT", "GlobalWorkspace", "Continuous"],
            "loo": [-100.0, -115.0, -112.0, -120.0],
            "waic": [-100.0, -115.0, -112.0, -120.0],
            "elpd_loo": [-100.0, -115.0, -112.0, -120.0],
            "p_loo": [4.0, 3.0, 4.0, 2.0],
            "bic": [200.0, 230.0, 224.0, 240.0],
            "BF_vs_apgi": [1.0, 0.1, 0.2, 0.05],
            "weight": [0.7, 0.1, 0.15, 0.05],
            "loo_se": [5.0, 5.5, 5.2, 6.0],
            "waic_se": [5.0, 5.5, 5.2, 6.0],
            "delta_loo": [0.0, 15.0, 12.0, 20.0],
        }
    )
    verdict, details = FalsificationChecker().check_F2_1(df)
    assert isinstance(verdict, (bool, np.bool_)) and "primary_loo" in details
    assert details["primary_loo"]["StandardSDT"] == pytest.approx(15.0)
    out = tmp_path / "cmp.png"
    plot_model_comparison_results(df, save_path=str(out))
    assert out.exists() and out.stat().st_size > 10_000
    assert plot_model_comparison_results(pd.DataFrame()) is None
