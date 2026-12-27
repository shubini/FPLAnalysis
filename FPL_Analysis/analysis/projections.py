"""Expected points for every player: form multiplied by fixture ease."""

import pandas as pd

from FPL_Analysis.analysis.fixtures import fixture_ease
from FPL_Analysis.analysis.form import add_opponents, form_scores
from FPL_Analysis.api.api import FPLClient

POSITIONS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def project(players, teams, history, fixtures, next_event, horizon=5):
    """Projection table, best first.

    `epoints` is expected points per gameweek over the next `horizon` gameweeks
    and `next_epoints` is for the next one alone. Neither accounts for injuries
    or suspensions: check `status` and `chance_next` (a percentage, missing when
    FPL has no news on the player).
    """
    last_event = int(fixtures["event"].max())
    events = list(range(next_event, min(next_event + horizon, last_event + 1)))
    form = players["id"].map(form_scores(history, teams)).fillna(0.0)
    ease = fixture_ease(fixtures, teams, events)
    next_ease = fixture_ease(fixtures, teams, events[:1])
    return projection_table(
        players,
        teams,
        form,
        epoints=form * players["team"].map(ease),
        next_epoints=form * players["team"].map(next_ease),
    )


def projection_table(players, teams, form, epoints, next_epoints):
    """The table shared by every projection method, best first."""
    cost = players["now_cost"] / 10
    table = pd.DataFrame(
        {
            "id": players["id"],
            "name": players["web_name"],
            "team": players["team"].map(teams.set_index("id")["short_name"]),
            "position": players["element_type"].map(POSITIONS),
            "cost": cost,
            "form": form,
            "epoints": epoints,
            "next_epoints": next_epoints,
            "value": epoints / cost,
            "status": players["status"],
            "chance_next": players["chance_of_playing_next_round"],
        }
    )
    return table.sort_values("epoints", ascending=False, ignore_index=True)


def load_history(client, players, fixtures):
    """Every player's finished matches this season, with opponents."""
    finished = fixtures.loc[fixtures["finished"].eq(True), "event"].dropna()
    gameweeks = [client.get_gameweek_points(int(e)) for e in sorted(finished.unique())]
    if not gameweeks:
        return pd.DataFrame(
            columns=["player_id", "event", "fixture", "points", "opponent"]
        )
    history = add_opponents(pd.concat(gameweeks), players, fixtures)

    # Players who changed clubs mid-season: their own history names each opponent.
    for player_id in history.loc[history["opponent"].isna(), "player_id"].unique():
        matches = pd.DataFrame(client.get_player(player_id)["history"])
        opponents = matches.set_index("fixture")["opponent_team"]
        rows = history["player_id"] == player_id
        history.loc[rows, "opponent"] = history.loc[rows, "fixture"].map(opponents)
    return history.dropna(subset=["opponent"])


def build_projections(client=None, horizon=5):
    """Fetch the latest data and return the projection table."""
    client = client or FPLClient()
    players, teams = client.get_players(), client.get_teams()
    events, fixtures = client.get_events(), client.get_fixtures()
    upcoming = events.loc[events["is_next"], "id"]
    if upcoming.empty:
        raise ValueError("The season has no gameweeks left to project.")
    history = load_history(client, players, fixtures)
    return project(players, teams, history, fixtures, int(upcoming.iloc[0]), horizon)
