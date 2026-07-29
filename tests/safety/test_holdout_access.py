import pytest

from refactored_engine.backtest.holdout import claim_holdout_access
from refactored_engine.persistence.database import Database


def test_holdout_access_is_persistent_and_reuse_requires_acknowledgement(tmp_path):
    url = f"sqlite:///{tmp_path / 'holdout.db'}"
    first_database = Database(url)
    first_database.initialize()
    first = claim_holdout_access(
        first_database,
        input_sha256="a" * 64,
        config_sha256="b" * 64,
        label="final-v1",
        acknowledge_reuse=False,
    )
    assert first["access_number"] == 1
    assert first["reused"] is False

    restarted = Database(url)
    restarted.initialize()
    with pytest.raises(RuntimeError, match="already accessed"):
        claim_holdout_access(
            restarted,
            input_sha256="a" * 64,
            config_sha256="b" * 64,
            label="final-v1",
            acknowledge_reuse=False,
        )
    second = claim_holdout_access(
        restarted,
        input_sha256="a" * 64,
        config_sha256="b" * 64,
        label="final-v1",
        acknowledge_reuse=True,
    )
    assert second["access_number"] == 2
    assert second["reused"] is True
    assert len(restarted.records("holdout_access")) == 2
