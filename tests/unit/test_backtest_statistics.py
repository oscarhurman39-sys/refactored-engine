from refactored_engine.backtest.statistics import deflated_sharpe_diagnostic


def metrics(period_sharpe=0.08, observations=1000):
    return {
        "period_sharpe": period_sharpe,
        "return_observation_count": observations,
        "return_skewness": -0.5,
        "return_kurtosis": 4.0,
    }


def test_deflated_sharpe_is_a_probability_and_discloses_trial_count():
    report = deflated_sharpe_diagnostic(
        metrics(), [0.01, 0.03, 0.05, 0.07, 0.08],
    )
    assert report["status"] == "COMPLETED"
    assert 0 <= report["deflated_sharpe_probability"] <= 1
    assert 0 <= report["probabilistic_sharpe_vs_zero"] <= 1
    assert report["disclosed_trial_count"] == 5
    assert report["is_proof_of_edge"] is False


def test_more_disclosed_trials_cannot_raise_significance_for_same_distribution():
    few = deflated_sharpe_diagnostic(metrics(), [0.01, 0.08])
    many = deflated_sharpe_diagnostic(
        metrics(), [0.01, 0.08, 0.01, 0.08, 0.01, 0.08, 0.01, 0.08],
    )
    assert many["expected_maximum_period_sharpe_after_trials"] >= few[
        "expected_maximum_period_sharpe_after_trials"
    ]
    assert many["deflated_sharpe_probability"] <= few["deflated_sharpe_probability"]


def test_deflated_sharpe_refuses_missing_trial_variance_or_short_samples():
    no_variance = deflated_sharpe_diagnostic(metrics(), [0.05, 0.05, 0.05])
    too_short = deflated_sharpe_diagnostic(metrics(observations=2), [0.01, 0.05])
    assert no_variance["status"] == "INSUFFICIENT_EVIDENCE"
    assert too_short["status"] == "INSUFFICIENT_EVIDENCE"
    assert no_variance["passes_95_pct_threshold"] is False


def test_independent_trial_count_cannot_exceed_disclosed_trials():
    try:
        deflated_sharpe_diagnostic(metrics(), [0.01, 0.05], independent_trials=3)
    except ValueError as error:
        assert "cannot exceed" in str(error)
    else:
        raise AssertionError("undisclosed trials must not be accepted")
