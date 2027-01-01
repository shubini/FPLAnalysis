import pandas as pd
import pytest

from FPL_Analysis.analysis.backtest import MODELS, compare, predict
from FPL_Analysis.analysis.table import league_table

RESULTS = pd.DataFrame(
    [
        (1, 1, 1, 2, 3, 0),
        (2, 1, 3, 4, 1, 1),
        (3, 2, 2, 3, 0, 1),
        (4, 2, 4, 1, 2, 2),
        (5, 3, 1, 3, 0, 5),
        (6, 3, 2, 4, 4, 0),
        (7, 4, 1, 4, 1, 0),
        (8, 4, 3, 2, 1, 0),
    ],
    columns=["id", "event", "team_h", "team_a", "team_h_score", "team_a_score"],
)


def season():
    rows = [
        (side, m.event, m.id, side + m.event, 90, other, "MID")
        for m in RESULTS.itertuples()
        for side, other in ((m.team_h, m.team_a), (m.team_a, m.team_h))
    ]
    columns = [
        "player_id",
        "event",
        "fixture",
        "points",
        "minutes",
        "opponent",
        "position",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_table_uses_only_earlier_results():
    # After two rounds: 1 and 3 have 4 points (margins +3, +1), 4 has 2, 2 has 0.
    assert league_table(RESULTS, before_event=3)["id"].tolist() == [1, 3, 4, 2]


def test_predictions_ignore_the_gameweek_being_predicted():
    history, results = season(), RESULTS.copy()
    before = predict(history, results, event=4)[list(MODELS)]
    history.loc[history["event"] >= 4, ["points", "minutes"]] = 99
    results.loc[results["event"] >= 4, ["team_h_score", "team_a_score"]] = [0, 9]
    after = predict(history, results, event=4)
    pd.testing.assert_frame_equal(before, after[list(MODELS)])
    assert after["actual"].eq(99).all()


def test_only_regular_starters_are_scored():
    history = season()
    history.loc[(history["player_id"] == 2) & (history["event"] < 4), "minutes"] = 10
    assert predict(history, RESULTS, event=4).index.tolist() == [1, 3, 4]


def test_compare_reports_the_gap_to_the_baseline():
    scores = pd.DataFrame(
        [
            ("s", e, m, v)
            for e in range(10)
            for m, v in (("base", e), ("better", e + 2))
        ],
        columns=["season", "event", "model", "picks"],
    )
    gaps = compare(scores, "picks", "base")
    assert gaps.loc["better"].tolist() == pytest.approx([2, 2, 2])
