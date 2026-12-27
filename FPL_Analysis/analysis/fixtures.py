"""How favourable each team's upcoming fixtures are."""

import pandas as pd


def fixture_ease_weight(position):
    """Boost by opponent league position: 0.50 for 1st, 1.45 for 20th."""
    return 0.45 + 0.05 * position


def fixture_ease(fixtures, teams, events):
    """Average ease per gameweek over `events`, indexed by team id.

    Higher is better. A double gameweek adds both matches and a blank adds
    nothing, so this scales a per-match score into a per-gameweek one.
    """
    if not len(events):
        raise ValueError("No gameweeks to rate.")
    upcoming = fixtures[fixtures["event"].isin(events)]
    home = upcoming[["team_h", "team_a"]].set_axis(["team", "opponent"], axis=1)
    away = upcoming[["team_a", "team_h"]].set_axis(["team", "opponent"], axis=1)
    matches = pd.concat([home, away])
    positions = teams.set_index("id")["position"]
    ease = fixture_ease_weight(matches["opponent"].map(positions))
    totals = ease.groupby(matches["team"]).sum()
    return totals.reindex(teams["id"], fill_value=0.0) / len(events)
