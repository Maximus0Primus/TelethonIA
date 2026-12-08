"""v14e.100 — the RT reads the versioned frozen file first, not the live kol_scores.json."""
import json
from unittest.mock import patch

import safe_scraper


def _write(path, kols):
    path.write_text(json.dumps({**kols, "_computed_at": 0,
                                "_kol_details": {k: {"score": v, "raw_hit_rate": 0.2, "tokens_called": 10}
                                                 for k, v in kols.items()}}))


def _load(frozen):
    safe_scraper._rt_kol_scores = {}
    safe_scraper._rt_kol_scores_loaded_at = 0.0
    with patch.object(safe_scraper, "RT_KOL_SCORES_FROZEN", frozen):
        return safe_scraper._rt_load_kol_scores()


def test_frozen_file_takes_precedence(tmp_path):
    frozen = tmp_path / "kol_scores_rt_frozen.json"
    _write(frozen, {"frozen_kol": 1.5})
    scores = _load(frozen)
    assert set(scores) == {"frozen_kol"}
    assert scores["frozen_kol"]["score"] == 1.5


def test_repo_frozen_file_is_valid():
    scores = _load(safe_scraper.RT_KOL_SCORES_FROZEN)
    assert len(scores) >= 40
    assert all(v["score"] > 0 and v["win_rate"] > 0 for v in scores.values())
