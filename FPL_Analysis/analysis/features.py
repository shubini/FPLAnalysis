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
SMOOTHED = ["points", "minutes", "goal_involvement", "bps"]
HALF_LIVES = [3, 8]  # Matches until a result counts half as much.
# The inputs that earned their place on past seasons.
INPUTS = [
    "points_last10",
    "minutes_last10",
    "clean_sheets_last10",
    "saves_last10",
    "bps_last10",
    "creativity_last10",
    "threat_last10",
    "expected_goals_last10",
    "expected_assists_last10",
    "defensive_contribution_last10",
    "points_season",
    "minutes_season",
    "clean_sheets_season",
    "saves_season",
    "bps_season",
    "creativity_season",
    "threat_season",
    "expected_goals_season",
    "expected_assists_season",
    "defensive_contribution_season",
    "minutes_last1",
    "minutes_last3",
    "gameweeks_ahead",
    "home",
    "position",
    "cost",
    "owned",
    "team_place",
    "opponent_place",
    "matches",
    "team_scored_season",
    "team_conceded_season",
    "team_xg_season",
    "team_xg_against_season",
    "opponent_scored_season",
    "opponent_conceded_season",
    "opponent_xg_season",
    "opponent_xg_against_season",
    "transfer_share",
    "transfer_share_per_owned",
    "points_smooth3",
    "points_smooth8",
    "minutes_smooth3",
    "minutes_smooth8",
    "goal_involvement_smooth3",
    "goal_involvement_smooth8",
    "bps_smooth3",
    "bps_smooth8",
    "attack",
    "threatened",
    "place_gap",
]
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
    rows["goal_involvement"] = rows["expected_goals"] + rows["expected_assists"]
    grouped = rows.groupby("player_id")
    for column in SMOOTHED:
        for half_life in HALF_LIVES:
            states[f"{column}_smooth{half_life}"] = grouped[column].transform(
                lambda values, h=half_life: values.ewm(halflife=h).mean()
            )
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
        opponent, home, position, cost (£m), owned (percent) and transfer_share.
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
        joined = joined.fillna({"matches": 0}).astype(float)
        joined["transfer_share"] = rows["transfer_share"].astype(float)
        joined["transfer_share_per_owned"] = joined["transfer_share"] / (
            joined["owned"] + 0.5
        )
        # Goals each side can expect: what one creates plus what the other allows.
        joined["attack"] = expected(joined, "team_", "opponent_")
        joined["threatened"] = expected(joined, "opponent_", "team_")
        joined["place_gap"] = joined["opponent_place"] - joined["team_place"]
        return joined[INPUTS]


def expected(inputs, attacker, defender):
    """Goals per match for one side, by expected goals where recorded."""
    created = inputs[f"{attacker}xg_season"].fillna(inputs[f"{attacker}scored_season"])
    allowed = inputs[f"{defender}xg_against_season"].fillna(
        inputs[f"{defender}conceded_season"]
    )
    return created + allowed


def transfer_share(net_transfers, event):
    """Net transfers as a percentage of that gameweek's transfers.

    A share, unlike a count, means the same midweek as at the deadline.
    """
    total = net_transfers.abs().groupby(event).transform("sum") / 2
    return (100 * net_transfers / total).where(total > 0)
