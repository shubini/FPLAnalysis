"""Inputs for the machine learning model, built only from earlier gameweeks."""

import pandas as pd

from FPL_Analysis.analysis.table import league_table

# Per-match stats found in both the season archive and the live API.
STATS = [
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "saves",
    "bonus",
    "bps",
    "influence",
    "creativity",
    "threat",
    "yellow_cards",
    "expected_goals",
    "expected_assists",
    "expected_goals_conceded",
    "defensive_contribution",
]
# Recorded as zero, not blank, in seasons before FPL published them.
LATE_STATS = STATS[-4:]
PLAYER_WINDOWS = {"last3": 3, "last10": 10, "season": 100}
TEAM_WINDOWS = {"last6": 6, "season": 100}
POSITION_CODES = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


def blank_unrecorded(history):
    """Mark late-arriving stats as missing in gameweeks that never recorded them."""
    history = history.copy()
    for stat in LATE_STATS:
        if stat not in history:
            history[stat] = float("nan")
        recorded = history.groupby("event")[stat].transform("sum") > 0
        history[stat] = history[stat].where(recorded)
    return history


def rolling_means(rows, key, columns, windows):
    """Averages over each key's latest rows, up to and including each row."""
    grouped = rows.groupby(key)[columns]
    return pd.concat(
        [
            grouped.rolling(size, min_periods=1)
            .mean()
            .droplevel(0)
            .add_suffix(f"_{label}")
            for label, size in windows.items()
        ],
        axis=1,
    )


def player_states(history):
    """Each player's averages after every match."""
    rows = history.sort_values(["player_id", "event", "fixture"], ignore_index=True)
    rows["full_match"] = (rows["minutes"] >= 60).astype(float)
    columns = ["points", "full_match", *STATS]
    states = rolling_means(rows, "player_id", columns, PLAYER_WINDOWS)
    states["minutes_last1"] = rows["minutes"]
    states["matches"] = rows.groupby("player_id").cumcount() + 1
    return pd.concat([rows[["player_id", "event"]], states], axis=1)


def team_states(history, fixtures):
    """Each team's goals and expected goals, for and against, after every match."""
    played = fixtures[fixtures["id"].isin(history["fixture"])]
    created = history.groupby(["fixture", "opponent"])["expected_goals"].sum(
        min_count=1
    )
    sides = []
    for team, other in (("h", "a"), ("a", "h")):
        side = pd.DataFrame(
            {
                "team": played[f"team_{team}"],
                "opponent": played[f"team_{other}"],
                "event": played["event"].astype(int),
                "fixture": played["id"],
                "scored": played[f"team_{team}_score"],
                "conceded": played[f"team_{other}_score"],
            }
        )
        for name, facing in (("xg", "opponent"), ("xg_against", "team")):
            keys = pd.MultiIndex.from_frame(side[["fixture", facing]])
            side[name] = created.reindex(keys).to_numpy()
        sides.append(side)
    rows = pd.concat(sides).sort_values(["team", "event", "fixture"], ignore_index=True)
    columns = ["scored", "conceded", "xg", "xg_against"]
    states = rolling_means(rows, "team", columns, TEAM_WINDOWS)
    return pd.concat([rows[["team", "event"]], states], axis=1)


def latest(states, key, event):
    """The last state of each player or team from before a gameweek."""
    before = states[states["event"] < event]
    return before.drop_duplicates(key, keep="last").set_index(key).drop(columns="event")


class FeatureBuilder:
    """Builds model inputs for any gameweek of one season."""

    def __init__(self, history, fixtures):
        # A match in progress already has a score, which must not count yet.
        fixtures = fixtures[fixtures["finished"].eq(True)]
        self.fixtures = fixtures
        history = blank_unrecorded(history)
        self.players = player_states(history)
        self.teams = team_states(history, fixtures)

    def build(self, upcoming, event):
        """Inputs for `upcoming` matches, knowing only results before `event`.

        `upcoming` has one row per player per match, with player_id, event, team,
        opponent, home, position, cost (£m) and owned (percent).
        """
        teams = latest(self.teams, "team", event)
        places = league_table(self.fixtures, event).set_index("id")["position"]
        rows = upcoming.reset_index(drop=True)
        inputs = pd.DataFrame(
            {
                "gameweeks_ahead": rows["event"] - event,
                "gameweek": event,
                "home": rows["home"].astype(int),
                "position": rows["position"].map(POSITION_CODES),
                "cost": rows["cost"],
                "owned": rows["owned"],
                "team_place": rows["team"].map(places),
                "opponent_place": rows["opponent"].map(places),
            }
        )
        parts = [
            inputs,
            latest(self.players, "player_id", event).reindex(rows["player_id"]),
            teams.reindex(rows["team"]).add_prefix("team_"),
            teams.reindex(rows["opponent"]).add_prefix("opponent_"),
        ]
        joined = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
        return joined.fillna({"matches": 0}).astype(float)
