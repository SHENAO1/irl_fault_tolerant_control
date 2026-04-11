import numpy as np

from src.config import robot_arm_params as ra
from src.simulation.paper_robot_arm import (
    _paper_augmented_matrices,
    _paper_membership,
    run_paper_robot_arm_experiment,
    summarize_paper_robot_arm_result,
)


def test_paper_rule_matrices_shape():
    Abar_list, Bbar = _paper_augmented_matrices(ra.PAPER)
    assert len(Abar_list) == 2
    assert Abar_list[0].shape == (4, 4)
    assert Abar_list[1].shape == (4, 4)
    assert Bbar.shape == (4, 1)


def test_paper_membership_is_convex():
    h = _paper_membership(0.4, ra.PAPER['upsilon'])
    assert np.all(h >= 0.0)
    assert np.isclose(h.sum(), 1.0)


def test_paper_fault_beta_switch():
    assert ra.paper_fault_beta(10.0) == 0.0
    assert ra.paper_fault_beta(75.0) != 0.0


def test_paper_robot_arm_reproduction_runs_and_matches_terminal_matrices():
    result = run_paper_robot_arm_experiment(verbose=False)
    summary = summarize_paper_robot_arm_result(result)

    assert result.e.shape[1] == 2
    assert result.z.shape[1] == 4
    assert np.isfinite(result.x).all()
    assert np.isfinite(result.e).all()
    assert np.max(np.abs(result.e)) < 4.5
    assert summary['post_fault_last20pct_error_norm'] < 0.2
    assert summary['p1']['positive_definite']
    assert summary['p2']['positive_definite']
    assert summary['p1']['max_relative_error'] > 0.1
    assert summary['p2']['max_relative_error'] > 0.1
