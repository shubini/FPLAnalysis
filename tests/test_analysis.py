import pandas as pd
import pytest

from FPL_Analysis.analysis.fixtures import fixture_ease
from FPL_Analysis.analysis.form import add_opponents, form_scores
from FPL_Analysis.analysis.projections import load_history, project

# Team 11 sits where past points are weighted exactly 1.0 (and future ones too).
TEAMS = pd.DataFrame(
    {
        "id": range(1, 21),
        "position": range(1, 21),
        "short_name": list("ABCDEFGHIJKLMNOPQRST"),
    }
)


def history(points, events=None, opponent=11):
    n = len(points)
    return pd.DataFrame(
        {
            "player_id": 1,
            "event": events or range(1, n + 1),
            "fixture": range(1, n + 1),
            "points": points,
            "opponent": opponent,
        }
    )


def fixtures(*rows):
    return pd.DataFrame(rows, columns=["id", "event", "team_h", "team_a", "finished"])


def test_older_matches_share_one_weight():
    # Older gameweeks 1 and 2 weigh 1/3 and 2/3; the last three weigh 1 each.
    expected = (3 * 1 / 3 + 6 * 2 / 3 + 1 + 2 + 3) / 4
    assert form_scores(history([3, 6, 1, 2, 3]), TEAMS)[1] == pytest.approx(expected)


def test_few_matches_are_a_plain_average():
    assert form_scores(history([2, 6]), TEAMS)[1] == pytest.approx(4)


def test_double_gameweek_counts_as_two_matches():
    scores = form_scores(history([9, 1, 2, 3], events=[1, 2, 4, 4]), TEAMS)
    assert scores[1] == pytest.approx((9 + 1 + 2 + 3) / 4)


def test_points_against_strong_teams_count_more():
    assert form_scores(history([2], opponent=1), TEAMS)[1] == pytest.approx(3.0)
    assert form_scores(history([2], opponent=20), TEAMS)[1] == pytest.approx(1.1)


def test_unfinished_matches_ignored_and_moved_players_flagged():
    players = pd.DataFrame({"id": [1, 2], "team": [5, 9]})
    points = pd.DataFrame(
        {"player_id": [1, 1, 2], "event": [1, 2, 1], "fixture": [1, 2, 1], "points": 2}
    )
    result = add_opponents(
        points, players, fixtures((1, 1, 5, 6, True), (2, 2, 7, 5, False))
    )
    assert result["fixture"].tolist() == [1, 1]
    assert result["opponent"].tolist()[0] == 6
    assert pd.isna(result["opponent"].tolist()[1])


def test_moved_players_get_opponents_from_their_own_history():
    class Client:
        def get_gameweek_points(self, event):
            return pd.DataFrame(
                {"player_id": [2], "event": [event], "fixture": [1], "points": [2]}
            )

        def get_player(self, player_id):
            return {"history": [{"fixture": 1, "opponent_team": 6}]}

    players = pd.DataFrame({"id": [2], "team": [9]})
    result = load_history(Client(), players, fixtures((1, 1, 5, 6, True)))
    assert result["opponent"].tolist() == [6]


def test_double_adds_and_blank_is_zero():
    ease = fixture_ease(
        fixtures((1, 1, 1, 11, False), (2, 1, 20, 1, False)), TEAMS, [1]
    )
    assert ease[1] == pytest.approx(1.0 + 1.45)
    assert ease[2] == 0


def test_projection_near_season_end_and_without_history():
    players = pd.DataFrame(
        {
            "id": [1, 2],
            "web_name": ["Played", "New"],
            "team": [1, 1],
            "element_type": [3, 4],
            "now_cost": [50, 45],
            "status": "a",
            "chance_of_playing_next_round": None,
        }
    )
    table = project(
        players, TEAMS, history([4]), fixtures((9, 38, 1, 11, False)), next_event=38
    )
    assert table["name"].tolist() == ["Played", "New"]
    assert table["epoints"].tolist() == pytest.approx([4, 0])
    assert table["value"].iloc[0] == pytest.approx(0.8)
