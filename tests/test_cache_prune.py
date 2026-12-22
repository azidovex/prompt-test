"""Tests for cache pruning by age and entry count."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompt_test.cache import ResponseCache
from prompt_test.cli import app
from prompt_test.types import PromptRequest, PromptResponse

runner = CliRunner()


def _seed(
    tmp_path: Path,
    request: PromptRequest,
    response: PromptResponse,
    ages_days: list[int],
) -> Path:
    cache_dir = tmp_path / "cache"
    now = time.time()
    with ResponseCache(path=cache_dir) as cache:
        for index in range(len(ages_days)):
            cache.set(f"k{index}", request, response)
        db_path = cache.path
    with sqlite3.connect(db_path) as conn:
        for index, age_days in enumerate(ages_days):
            conn.execute(
                "UPDATE cache_entries SET created_at = ? WHERE cache_key = ?",
                (now - age_days * 86_400, f"k{index}"),
            )
    return cache_dir


def test_prune_by_max_age(
    tmp_path: Path,
    sample_request: PromptRequest,
    sample_response: PromptResponse,
) -> None:
    cache_dir = _seed(tmp_path, sample_request, sample_response, [40, 10, 1])
    with ResponseCache(path=cache_dir) as cache:
        assert cache.prune(max_age_seconds=30 * 86_400) == 1
        assert cache.stats().entries == 2
        assert cache.get("k0") is None
        assert cache.get("k2") is not None


def test_prune_by_max_entries_keeps_newest(
    tmp_path: Path,
    sample_request: PromptRequest,
    sample_response: PromptResponse,
) -> None:
    cache_dir = _seed(tmp_path, sample_request, sample_response, [3, 2, 1, 0])
    with ResponseCache(path=cache_dir) as cache:
        assert cache.prune(max_entries=2) == 2
        assert cache.stats().entries == 2
        assert cache.get("k0") is None
        assert cache.get("k1") is None
        assert cache.get("k3") is not None


def test_prune_combined_and_dry_run(
    tmp_path: Path,
    sample_request: PromptRequest,
    sample_response: PromptResponse,
) -> None:
    cache_dir = _seed(tmp_path, sample_request, sample_response, [40, 20, 10, 1])
    with ResponseCache(path=cache_dir) as cache:
        # k0 is too old; k0/k1 are beyond the two newest. Union is 2, not 3.
        assert (
            cache.prune(
                max_age_seconds=30 * 86_400, max_entries=2, dry_run=True
            )
            == 2
        )
        assert cache.stats().entries == 4
        assert cache.prune(max_age_seconds=30 * 86_400, max_entries=2) == 2
        assert cache.stats().entries == 2


def test_prune_requires_a_non_negative_limit(tmp_path: Path) -> None:
    with ResponseCache(path=tmp_path / "cache") as cache:
        with pytest.raises(ValueError, match="at least one"):
            cache.prune()
        with pytest.raises(ValueError, match="non-negative"):
            cache.prune(max_age_seconds=-1)
        with pytest.raises(ValueError, match="non-negative"):
            cache.prune(max_entries=-1)


def test_cli_prune_dry_run_then_real(
    tmp_path: Path,
    sample_request: PromptRequest,
    sample_response: PromptResponse,
) -> None:
    cache_dir = _seed(tmp_path, sample_request, sample_response, [40, 1])
    dry = runner.invoke(
        app,
        ["cache", "prune", "--max-age-days", "30", "--dry-run", "-d", str(cache_dir)],
    )
    assert dry.exit_code == 0, dry.output
    assert "Would prune 1" in dry.output
    with ResponseCache(path=cache_dir) as cache:
        assert cache.stats().entries == 2
    real = runner.invoke(
        app, ["cache", "prune", "--max-age-days", "30", "-d", str(cache_dir)]
    )
    assert real.exit_code == 0, real.output
    assert "Pruned 1" in real.output
    with ResponseCache(path=cache_dir) as cache:
        assert cache.stats().entries == 1


def test_cli_prune_missing_cache_reports_zero(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["cache", "prune", "--max-entries", "2", "-d", str(tmp_path / "missing")],
    )
    assert result.exit_code == 0, result.output
    assert "Pruned 0 entries" in result.output


@pytest.mark.parametrize(
    "args",
    [[], ["--max-age-days=-1"], ["--max-entries=-1"]],
)
def test_cli_prune_validation_exits_2(tmp_path: Path, args: list[str]) -> None:
    result = runner.invoke(
        app, ["cache", "prune", *args, "-d", str(tmp_path / "cache")]
    )
    assert result.exit_code == 2, result.output
