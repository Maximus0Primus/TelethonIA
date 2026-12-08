"""v14e.100 — a failed KOL recompute must not be retried on every cycle.

Jul→Dec 2026 the recompute timed out (57014) on every attempt; with no cache
written, each batch cycle re-ran the full paginated scan → #1 Disk IO consumer.
"""
from unittest.mock import patch

import kol_scorer


def _reset(tmp_path):
    kol_scorer._last_failure_at = 0.0
    return patch.object(kol_scorer, "CACHE_FILE", tmp_path / "kol_scores.json")


def test_failure_is_not_retried_within_backoff(tmp_path):
    with _reset(tmp_path), patch.object(
        kol_scorer, "compute_kol_scores", side_effect=RuntimeError("57014")
    ) as comp:
        assert kol_scorer.get_kol_scores() == {}
        assert kol_scorer.get_kol_scores() == {}
        assert kol_scorer.get_kol_scores() == {}
        assert comp.call_count == 1


def test_retry_after_backoff_expires(tmp_path):
    with _reset(tmp_path), patch.object(
        kol_scorer, "compute_kol_scores", side_effect=[RuntimeError("57014"), {"a": 1.0}]
    ) as comp:
        assert kol_scorer.get_kol_scores() == {}
        kol_scorer._last_failure_at -= kol_scorer.FAILURE_BACKOFF + 1
        assert kol_scorer.get_kol_scores() == {"a": 1.0}
        assert comp.call_count == 2


def test_success_path_unchanged(tmp_path):
    with _reset(tmp_path), patch.object(
        kol_scorer, "compute_kol_scores", return_value={"k": 2.0}
    ) as comp:
        assert kol_scorer.get_kol_scores() == {"k": 2.0}
        assert comp.call_count == 1
