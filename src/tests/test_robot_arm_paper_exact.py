from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np

from src.config import robot_arm_params as ra
from src.simulation.paper_robot_arm_exact import (
    _paper_augmented_matrices_exact,
    _paper_exact_rule_control,
    _paper_membership,
    run_paper_robot_arm_exact_experiment,
    summarize_paper_robot_arm_exact_result,
    write_paper_robot_arm_exact_summary,
)


def test_paper_exact_rule_matrices_shape():
    Abar_list, Bbar = _paper_augmented_matrices_exact(ra.PAPER_EXACT)
    assert len(Abar_list) == 2
    assert Abar_list[0].shape == (4, 4)
    assert Abar_list[1].shape == (4, 4)
    assert Bbar.shape == (4, 1)


def test_paper_exact_membership_is_convex():
    h = _paper_membership(0.4, ra.PAPER_EXACT['upsilon'])
    assert np.all(h >= 0.0)
    assert np.isclose(h.sum(), 1.0)


def test_paper_exact_source_does_not_use_lqr_baseline_or_are():
    source = inspect.getsource(_paper_exact_rule_control)
    module_source = inspect.getsource(inspect.getmodule(_paper_exact_rule_control))
    assert 'gains_base' not in module_source
    assert 'solve_continuous_are' not in module_source
    assert 'paper_anchor' not in module_source
    assert 'baseline' not in source.lower()


def test_paper_exact_runs_and_writes_summary():
    result = run_paper_robot_arm_exact_experiment(verbose=False)
    summary = summarize_paper_robot_arm_exact_result(
        result,
        paper_targets=(ra.PAPER['paper_p1'], ra.PAPER['paper_p2']),
    )

    assert result.e.shape[1] == 2
    assert result.z.shape[1] == 4
    assert np.isfinite(result.x).all()
    assert np.isfinite(result.e).all()
    assert np.isfinite(result.p1_final).all()
    assert np.isfinite(result.p2_final).all()
    assert result.baseline_used is False
    assert result.target_anchor_used is False
    assert summary['max_error_norm'] < 10.0
    assert summary['post_fault_last20pct_error_norm'] < 1.0

    summary_path = Path('results') / 'paper_exact_test_summary.md'
    write_paper_robot_arm_exact_summary(
        result,
        summary_path,
        paper_targets=(ra.PAPER['paper_p1'], ra.PAPER['paper_p2']),
    )
    content = summary_path.read_text(encoding='utf-8')
    assert 'baseline_used: False' in content
    assert 'target_anchor_used: False' in content
    assert 'Paper target (report only, not used as anchor)' in content
    summary_path.unlink(missing_ok=True)
