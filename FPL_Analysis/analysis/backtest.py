"""Replay seasons to see how well projections would have predicted points.

Every prediction for a gameweek uses only earlier gameweeks, including the league
table as it stood then. Run with `uv run python -m FPL_Analysis.analysis.backtest`.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

from FPL_Analysis.analysis.fixtures import fixture_ease_weight
from FPL_Analysis.analysis.features import STATS, transfer_share
from FPL_Analysis.analysis.form import form_scores
from FPL_Analysis.analysis.projections import POSITIONS
from FPL_Analysis.analysis.table import league_table
from FPL_Analysis.api.api import DEFAULT_CACHE_DIR, FPLClient

ARCHIVE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
PAST_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
FIRST_EVENT = 6  # Earlier league tables and form are mostly noise.
REGULAR_MINUTES = 60
NEUTRAL_POSITION = 11  # Where both opponent weights equal 1.

# name: (matches averaged, opponent effect on past points, fixture effect)
# An effect of 1 is the model as written, 0 switches that part off.
MODELS = {
    "model": ("form", 1, 1),
    "model, no fixture effect": ("form", 1, 0),
    "model, no opponent effect": ("form", 0, 1),
    "form only": ("form", 0, 0),
    "season average": ("season", 0, 0),
    "season average, 1/4 fixtures": ("season", 0, 0.25),
    "season average, 1/2 fixtures": ("season", 0, 0.5),
    "season average, full fixtures": ("season", 0, 1),
    "season average, 1/2 both": ("season", 0.5, 0.5),
}


def soften(teams, effect):
    """Pull positions towards neutral, which scales both opponent weights."""
    position = NEUTRAL_POSITION + effect * (teams["position"] - NEUTRAL_POSITION)
    return teams.assign(position=position)


def predict(history, fixtures, event, horizon=1):
    """Predicted and actual points per gameweek for regular starters.

    Regulars averaged at least REGULAR_MINUTES over their last three matches.
    """
    past = history[history["event"] < event]
    window = history[history["event"].between(event, event + horizon - 1)]
    teams = league_table(fixtures, event)

    recent = past.sort_values(["event", "fixture"]).groupby("player_id").tail(3)
    minutes = recent.groupby("player_id")["minutes"].mean()
    regulars = minutes.index[minutes >= REGULAR_MINUTES]
    players = regulars.intersection(window["player_id"].unique())
    past = past[past["player_id"].isin(players)]
    window = window[window["player_id"].isin(players)]

    result = pd.DataFrame(index=players)
    result["position"] = window.groupby("player_id")["position"].first()
    result["actual"] = window.groupby("player_id")["points"].sum() / horizon
    for name, (matches, past_effect, fixture_effect) in MODELS.items():
        # Counting every match as recent gives a plain season average.
        recent_matches = 3 if matches == "form" else 1000
        form = form_scores(past, soften(teams, past_effect), recent_matches)
        positions = soften(teams, fixture_effect).set_index("id")["position"]
        ease = fixture_ease_weight(window["opponent"].map(positions))
        result[name] = form * ease.groupby(window["player_id"]).sum() / horizon
    return result


def score(predictions, per_position=5):
    """Rank correlation, average error, bias, and points from the top picks."""
    rows = {}
    for name in predictions.columns.drop(["position", "actual"]):
        predicted, actual = predictions[name], predictions["actual"]
        picks = (
            predictions.sort_values(name, ascending=False)
            .groupby("position")
            .head(per_position)
        )
        rows[name] = {
            "correlation": predicted.rank().corr(actual.rank()),
            "error": (predicted - actual).abs().mean(),
            "bias": (predicted - actual).mean(),
            "picks": picks["actual"].mean(),
        }
    return pd.DataFrame(rows).T.rename_axis("model")


def backtest(history, fixtures, horizon=1):
    """Scores for every model and gameweek of one season."""
    events = range(FIRST_EVENT, int(history["event"].max()) - horizon + 2)
    scores = {
        event: score(predict(history, fixtures, event, horizon))
        for event in events
        if (history["event"] == event).any()
    }
    return pd.concat(scores, names=["event"]).reset_index()


def compare(scores, metric, baseline, block=5, draws=2000, seed=0):
    """Each model's average gap to `baseline`, with a 95% interval.

    Resamples blocks of neighbouring gameweeks, as their results are related.
    """
    table = scores.pivot(index=["season", "event"], columns="model", values=metric)
    gaps = table.sub(table[baseline], axis=0).drop(columns=baseline)
    blocks = [
        season.iloc[start : start + block]
        for _, season in gaps.groupby(level="season")
        for start in range(0, len(season), block)
    ]
    sums = np.array([b.sum().to_numpy() for b in blocks])
    counts = np.array([b.notna().sum().to_numpy() for b in blocks])
    chosen = np.random.default_rng(seed).integers(
        len(blocks), size=(draws, len(blocks))
    )
    means = sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    return pd.DataFrame({"gap": gaps.mean(), "low": low, "high": high})


def load_past_season(season):
    """History and fixtures from the public Fantasy-Premier-League archive."""
    frames = []
    for name in ("gws/merged_gw.csv", "fixtures.csv"):
        path = DEFAULT_CACHE_DIR / "past" / f"{season}-{name.split('/')[-1]}"
        if not path.exists():
            data = pd.read_csv(f"{ARCHIVE}/{season}/{name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(path, index=False)
        frames.append(pd.read_csv(path))
    matches, fixtures = frames
    matches = matches[matches["position"] != "AM"]  # 2024-25 assistant managers
    matches = matches.drop_duplicates(["element", "fixture"])
    # The archive's `xP` (FPL's own forecast) is left out: it was saved after the
    # matches and already reflects them, so it cannot be compared fairly.
    history = pd.DataFrame(
        {
            "player_id": matches["element"],
            "event": matches["GW"],
            "fixture": matches["fixture"],
            "points": matches["total_points"],
            "minutes": matches["minutes"],
            "opponent": matches["opponent_team"],
            "position": matches["position"].replace("GK", "GKP"),
            "home": matches["was_home"].astype(bool),
            "cost": matches["value"] / 10,
            "selected": matches["selected"],
            "net_transfers": matches["transfers_balance"],
        }
    )
    stats = matches.reindex(columns=[s for s in STATS if s != "minutes"])
    return finish_history(pd.concat([history, stats], axis=1), fixtures), fixtures


def finish_history(history, fixtures):
    """Add each player's team at the time, ownership and share of transfers."""
    sides = history["fixture"].map(fixtures.set_index("id")["team_h"])
    away = history["fixture"].map(fixtures.set_index("id")["team_a"])
    history["team"] = sides.where(history["home"], away).astype(int)
    # Every manager owns 15 players, so total selections give the manager count.
    # Teams without a match are absent, so a dip means missing rows, not managers.
    once = history.drop_duplicates(["player_id", "event"])
    managers = (once.groupby("event")["selected"].sum() / 15).cummax()
    history["owned"] = 100 * history["selected"] / history["event"].map(managers)
    share = transfer_share(once["net_transfers"], once["event"])
    keys = pd.MultiIndex.from_frame(once[["player_id", "event"]])
    history = history.join(
        pd.Series(share.to_numpy(), keys, name="transfer_share"),
        on=["player_id", "event"],
    )
    return history.drop(columns=["selected", "net_transfers"])


def load_current_season(client=None):
    """History and fixtures for this season's completed gameweeks.

    Past prices are only published per player, so this makes a request for each.
    """
    client = client or FPLClient()
    players, events = client.get_players(), client.get_events()
    fixtures = client.get_fixtures()
    with ThreadPoolExecutor(4) as pool:
        details = list(pool.map(client.get_player, players["id"]))
    matches = pd.DataFrame([row for player in details for row in player["history"]])
    complete = events.loc[events["finished"].eq(True), "id"]
    matches = matches[matches["round"].isin(complete)]
    position = players.set_index("id")["element_type"].map(POSITIONS)
    history = pd.DataFrame(
        {
            "player_id": matches["element"],
            "event": matches["round"],
            "fixture": matches["fixture"],
            "points": matches["total_points"],
            "opponent": matches["opponent_team"],
            "position": matches["element"].map(position),
            "home": matches["was_home"].astype(bool),
            "cost": matches["value"] / 10,
            "selected": matches["selected"],
            "net_transfers": matches["transfers_balance"],
        }
    )
    stats = matches[STATS].astype(float)
    return finish_history(pd.concat([history, stats], axis=1), fixtures), fixtures


def run_season(season):
    if season == "current":
        history, fixtures = load_current_season()
    else:
        history, fixtures = load_past_season(season)
    return [
        backtest(history, fixtures, horizon).assign(season=season, horizon=horizon)
        for horizon in (1, 5)
    ]


def main():
    with ProcessPoolExecutor() as pool:
        results = pool.map(run_season, [*PAST_SEASONS, "current"])
        scores = pd.concat(frame for frames in results for frame in frames)
    metrics = ["correlation", "error", "bias", "picks"]
    for horizon, group in scores.groupby("horizon"):
        for label, part in {
            "past seasons": group[group["season"] != "current"],
            "this season": group[group["season"] == "current"],
        }.items():
            weeks = len(part[["season", "event"]].drop_duplicates())
            print(f"\n=== {horizon} gameweek(s) ahead, {label}, {weeks} predictions")
            print(part.groupby("model")[metrics].mean().round(3).to_string())
            for metric in ("correlation", "picks"):
                print(f"\n{metric}: gap to the season average, 95% interval")
                gaps = compare(part, metric, "season average")
                print(gaps.round(3).to_string())


if __name__ == "__main__":
    main()
