"""How well players have been scoring, adjusted for who they played."""

import pandas as pd


def opponent_strength_weight(position):
    """Credit for points by opponent league position: 1.50 for 1st, 0.55 for 20th."""
    return 1.55 - 0.05 * position


def add_opponents(points, players, fixtures):
    """Add an `opponent` column, dropping matches that have not finished.

    `opponent` is missing where the player has since changed clubs, because their
    current team then played in neither side of the fixture.
    """
    finished = fixtures.loc[fixtures["finished"].eq(True), ["id", "team_h", "team_a"]]
    merged = points.merge(
        finished.rename(columns={"id": "fixture"}), on="fixture"
    ).merge(players[["id", "team"]].rename(columns={"id": "player_id"}), on="player_id")
    at_home = merged["team"] == merged["team_h"]
    away = merged["team"] == merged["team_a"]
    merged["opponent"] = (
        merged["team_a"].where(at_home, merged["team_h"]).where(at_home | away)
    )
    return merged[["player_id", "event", "fixture", "points", "opponent"]]


def form_scores(history, teams, recent_matches=3, older_weight=1.0):
    """Weighted average points per match, indexed by player id.

    Each of the last `recent_matches` counts fully. All earlier matches share
    `older_weight` between them, later gameweeks taking a larger share. Matches
    are counted individually, so double and blank gameweeks need no special care.
    """
    matches = history.sort_values(["player_id", "event", "fixture"])
    positions = teams.set_index("id")["position"]
    adjusted = matches["points"] * opponent_strength_weight(
        matches["opponent"].map(positions)
    )

    from_latest = matches.groupby("player_id").cumcount(ascending=False)
    older_events = matches["event"].where(from_latest >= recent_matches)
    older_total = older_events.groupby(matches["player_id"]).transform("sum")
    weights = (older_weight * older_events / older_total).fillna(1.0)

    totals = (
        pd.DataFrame({"points": adjusted * weights, "weight": weights})
        .groupby(matches["player_id"])
        .sum()
    )
    return (totals["points"] / totals["weight"]).rename("form")
