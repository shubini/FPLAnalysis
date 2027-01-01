import pandas as pd
import pytest

from FPL_Analysis.analysis.features import STATS, FeatureBuilder, transfer_share
from FPL_Analysis.analysis.ml import (
    TRAINING_CODE,
    build_ml_projections,
    model_path,
    season_samples,
)

# Four teams, one player each (player id = team id), over three gameweeks.
FIXTURES = pd.DataFrame(
    [
        (1, 1, 1, 2, 3, 0, True),
        (2, 1, 3, 4, 1, 1, True),
        (3, 2, 2, 3, 0, 1, True),
        (4, 2, 4, 1, 2, 2, True),
        (5, 3, 1, 3, 0, 5, True),
        (6, 3, 2, 4, 4, 0, True),
        (7, 4, 1, 4, None, None, False),
        (8, 4, 2, 1, None, None, False),
    ],
    columns=[
        "id",
        "event",
        "team_h",
        "team_a",
        "team_h_score",
        "team_a_score",
        "finished",
    ],
)


def season():
    rows = [
        {
            **dict.fromkeys(STATS, 1.0),
            "minutes": 90,
            "player_id": team,
            "team": team,
            "opponent": other,
            "event": m.event,
            "fixture": m.id,
            "points": team + m.event,
            "home": home,
            "position": "MID",
            "cost": 5.0 + m.event,
            "owned": 10.0,
            "transfer_share": 1.0,
        }
        for m in FIXTURES[FIXTURES["finished"]].itertuples()
        for team, other, home in (
            (m.team_h, m.team_a, True),
            (m.team_a, m.team_h, False),
        )
    ]
    return pd.DataFrame(rows)


def test_inputs_do_not_change_with_later_results():
    history, fixtures = season(), FIXTURES.copy()
    upcoming = history[history["event"] == 3]
    before = FeatureBuilder(history, fixtures).build(upcoming, 3)
    later = history["event"] >= 3
    history.loc[later, ["points", "minutes", "goals_scored", "bps"]] = 50
    fixtures.loc[fixtures["event"] >= 3, ["team_h_score", "team_a_score"]] = [0, 9]
    after = FeatureBuilder(history, fixtures).build(upcoming, 3)
    pd.testing.assert_frame_equal(before, after)
    assert before["points_season"].tolist() == pytest.approx(
        [upcoming["player_id"].iloc[i] + 1.5 for i in range(4)]
    )


def test_samples_use_the_price_at_prediction_time():
    inputs, keys = season_samples(season(), FIXTURES)
    assert keys["predicted_at"].tolist() == [2] * 8 + [3] * 4
    assert inputs["gameweeks_ahead"].tolist() == [0] * 4 + [1] * 4 + [0] * 4
    assert inputs["cost"].tolist() == [7.0] * 8 + [8.0] * 4


def test_stats_recorded_as_zero_count_as_missing():
    history = season().assign(expected_goals=0.0)
    inputs, _ = season_samples(history, FIXTURES)
    assert inputs["expected_goals_season"].isna().all()
    assert inputs["points_season"].notna().all()


class FakeClient:
    def get_players(self):
        return pd.DataFrame(
            {
                "id": [1, 2, 9],
                "web_name": ["One", "Two", "New"],
                "team": [1, 2, 3],
                "element_type": 3,
                "now_cost": 50,
                "selected_by_percent": "10.0",
                "transfers_in_event": 5,
                "transfers_out_event": 1,
                "status": "a",
                "chance_of_playing_next_round": None,
            }
        )

    def get_teams(self):
        return pd.DataFrame(
            {"id": range(1, 5), "position": range(1, 5), "short_name": list("ABCD")}
        )

    def get_events(self):
        return pd.DataFrame({"id": [3, 4], "is_next": [False, True]})

    def get_fixtures(self):
        return FIXTURES

    def get_gameweek_points(self, event):
        columns = ["player_id", "event", "fixture", "points", *STATS]
        return season().loc[lambda d: d["event"] == event, columns]


class TwoPointsAMatch:
    feature_names_in_ = ["home", "points_season"]

    def predict(self, inputs):
        return [2.0] * len(inputs)


def test_live_projections_add_doubles_and_blanks():
    table = build_ml_projections(FakeClient(), 1, TwoPointsAMatch())
    points = table.set_index("name")["epoints"]
    # Team 1 plays twice, team 2 once, and team 3 not at all.
    assert points.to_dict() == {"One": 4.0, "Two": 2.0, "New": 0.0}


def test_horizon_is_limited():
    with pytest.raises(ValueError, match="at most 5"):
        build_ml_projections(FakeClient(), 6)


def test_transfer_share_is_the_same_midweek_and_at_the_deadline():
    event = pd.Series([1, 1, 1])
    final = transfer_share(pd.Series([300, -100, -200]), event)
    assert final.tolist() == pytest.approx([100, -100 / 3, -200 / 3])
    midweek = transfer_share(pd.Series([30, -10, -20]), event)
    assert midweek.tolist() == pytest.approx(final.tolist())
    assert transfer_share(pd.Series([0, 0, 0]), event).isna().all()


@pytest.mark.parametrize("edited", [file.name for file in TRAINING_CODE])
def test_editing_training_code_gives_a_new_model_file(tmp_path, edited):
    copies = [tmp_path / file.name for file in TRAINING_CODE]
    for file, copy in zip(TRAINING_CODE, copies):
        copy.write_bytes(file.read_bytes())
    assert model_path(copies) == model_path()
    with (tmp_path / edited).open("a") as file:
        file.write("\n# edited")
    assert model_path(copies) != model_path()
