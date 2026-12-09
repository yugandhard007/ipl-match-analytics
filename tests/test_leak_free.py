"""Run with: python -m pytest tests/"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leak_free_features import add_leak_free_features  # noqa: E402

COLS = ["venue_winpct_diff", "strength_diff", "team1_toss_winrate"]


def _fixture(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        t1, t2 = rng.choice(list("ABCDEF"), 2, replace=False)
        rows.append(dict(date=pd.Timestamp("2008-04-01") + pd.Timedelta(days=i // 2), season=2008 + i // 25,
                         venue=rng.choice(["V1", "V2", "V3"]), team1=t1, team2=t2,
                         toss_winner=rng.choice([t1, t2]), winner=rng.choice([t1, t2])))
    return pd.DataFrame(rows)


def test_own_result_never_changes_own_features():
    df = _fixture()
    j = 150
    flipped = df.copy()
    flipped.loc[j, "winner"] = df.loc[j, "team2"] if df.loc[j, "winner"] == df.loc[j, "team1"] else df.loc[j, "team1"]
    a = add_leak_free_features(df).sort_values("date").reset_index(drop=True)
    b = add_leak_free_features(flipped).sort_values("date").reset_index(drop=True)
    same_day = a["date"] == df.loc[j, "date"]
    assert np.allclose(a.loc[same_day, COLS].values, b.loc[same_day, COLS].values)
    later = a["date"] > df.loc[j, "date"]
    assert not np.allclose(a.loc[later, COLS].values, b.loc[later, COLS].values)


def test_first_match_uses_prior_only():
    a = add_leak_free_features(_fixture())
    assert a.loc[0, "venue_matches_team1_prior"] == 0
    assert abs(a.loc[0, "venue_winpct_diff"]) < 1e-12
