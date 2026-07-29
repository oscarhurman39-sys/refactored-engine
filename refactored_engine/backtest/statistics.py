from __future__ import annotations

from math import e, sqrt
from statistics import NormalDist, mean, pstdev
from typing import Iterable


EULER_MASCHERONI = 0.5772156649015329


def deflated_sharpe_diagnostic(
    metrics: dict[str, object],
    trial_period_sharpes: Iterable[float],
    *,
    independent_trials: int | None = None,
) -> dict[str, object]:
    """Bailey/Lopez de Prado DSR as a probability in [0, 1].

    This uses the non-annualized Sharpe at the return-observation frequency.
    It follows equations 1 and 2 of Bailey and Lopez de Prado (2014), DOI
    10.3905/jpm.2014.40.5.094. Correlated trials and serially correlated returns
    can make the result optimistic, so the diagnostic is evidence, not proof.
    """
    trials = [float(value) for value in trial_period_sharpes]
    sample_length = int(metrics.get("return_observation_count", 0))
    observed = float(metrics.get("period_sharpe", 0.0))
    skewness = float(metrics.get("return_skewness", 0.0))
    kurtosis = float(metrics.get("return_kurtosis", 3.0))
    requested_trials = independent_trials if independent_trials is not None else len(trials)
    if requested_trials < 2 or len(trials) < 2:
        return _insufficient(
            "At least two disclosed trial Sharpe ratios are required",
            observed, sample_length, requested_trials,
        )
    if requested_trials > len(trials):
        raise ValueError("independent_trials cannot exceed disclosed trial results")
    if sample_length < 3:
        return _insufficient(
            "At least three return observations are required",
            observed, sample_length, requested_trials,
        )
    trial_mean = mean(trials)
    trial_std = pstdev(trials)
    if trial_std == 0:
        return _insufficient(
            "Trial Sharpe ratios have no variance; a selection threshold cannot be estimated",
            observed, sample_length, requested_trials,
        )

    normal = NormalDist()
    expected_maximum = trial_mean + trial_std * (
        (1 - EULER_MASCHERONI) * normal.inv_cdf(1 - 1 / requested_trials)
        + EULER_MASCHERONI * normal.inv_cdf(1 - 1 / (requested_trials * e))
    )
    denominator_squared = (
        1 - skewness * observed + ((kurtosis - 1) / 4) * observed * observed
    )
    if denominator_squared <= 0:
        return _insufficient(
            "Observed return moments produce an invalid Sharpe uncertainty estimate",
            observed, sample_length, requested_trials,
        )
    scale = sqrt(sample_length - 1) / sqrt(denominator_squared)
    probabilistic_vs_zero = normal.cdf(observed * scale)
    deflated = normal.cdf((observed - expected_maximum) * scale)
    return {
        "type": "deflated_sharpe_diagnostic",
        "status": "COMPLETED",
        "deflated_sharpe_probability": _probability(deflated),
        "probabilistic_sharpe_vs_zero": _probability(probabilistic_vs_zero),
        "observed_period_sharpe": observed,
        "expected_maximum_period_sharpe_after_trials": expected_maximum,
        "return_observation_count": sample_length,
        "return_skewness": skewness,
        "return_kurtosis": kurtosis,
        "disclosed_trial_count": len(trials),
        "assumed_independent_trials": requested_trials,
        "passes_95_pct_threshold": deflated >= 0.95,
        "is_proof_of_edge": False,
        "limitations": [
            "The formula does not remove look-ahead, bad fills, or data errors.",
            "Treating correlated parameter trials as independent is an approximation.",
            "Serial correlation in returns can overstate significance.",
        ],
    }


def _insufficient(
    reason: str, observed: float, sample_length: int, independent_trials: int
) -> dict[str, object]:
    return {
        "type": "deflated_sharpe_diagnostic",
        "status": "INSUFFICIENT_EVIDENCE",
        "reason": reason,
        "observed_period_sharpe": observed,
        "return_observation_count": sample_length,
        "assumed_independent_trials": independent_trials,
        "passes_95_pct_threshold": False,
        "is_proof_of_edge": False,
    }


def _probability(value: float) -> float:
    return min(1.0, max(0.0, float(value)))
