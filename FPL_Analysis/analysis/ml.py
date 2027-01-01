"""Machine learning projections, trained on the last five completed seasons.

The model predicts a player's points in one match from what was known before a
gameweek: their recent and season stats, price, ownership and transfers, both teams' results,
and home or away. Matches up to five gameweeks ahead are predicted directly.

Run `uv run python -m FPL_Analysis.analysis.ml` to test it on this season, which
it is never trained on.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor

from FPL_Analysis.analysis.backtest import (
    FIRST_EVENT,
    PAST_SEASONS,
    compare,
    load_current_season,
    load_past_season,
    predict,
    score,
)
from FPL_Analysis.analysis.features import FeatureBuilder, transfer_share
from FPL_Analysis.analysis.form import form_scores
from FPL_Analysis.analysis.projections import (
    POSITIONS,
    load_history,
    projection_table,
)
from FPL_Analysis.api.api import DEFAULT_CACHE_DIR, FPLClient

MAX_HORIZON = 5
NEXT_GAMEWEEK_WEIGHT = 3
SETTINGS = {
    "learning_rate": 0.03,
    "max_iter": 200,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 1000,
    "max_features": 0.3,
    "l2_regularization": 10,
    "random_state": 0,
}
# All the code that loads past seasons, builds inputs and trains the model.
TRAINING_CODE = [
    Path(__file__).with_name(name)
    for name in ("backtest.py", "features.py", "ml.py", "table.py")
]


def model_path(code=TRAINING_CODE):
    """Where the model is saved, named after the code that trains it.

    Any edit to that code gives a new name, so a stale model is never used. That
    means some needless retraining, but no list of settings to keep up to date.
    """
    design = hashlib.sha256(sklearn.__version__.encode())
    for file in code:
        design.update(hashlib.sha256(file.read_bytes()).digest())
    return DEFAULT_CACHE_DIR / f"model-{design.hexdigest()[:12]}.joblib"


def make_model():
    """Many small, slow-learning trees, tuned on past seasons only."""
    return HistGradientBoostingRegressor(**SETTINGS)


def season_samples(history, fixtures):
    """Inputs and points for every match, seen from up to five gameweeks before."""
    builder = FeatureBuilder(history, fixtures)
    ordered = history.sort_values(["event", "fixture"])
    keys, inputs = [], []
    for event in range(2, int(history["event"].max()) + 1):
        window = history[history["event"].between(event, event + MAX_HORIZON - 1)]
        # Price, ownership and transfers as they stood when predicting, not at the match.
        known = ordered[ordered["event"] <= event].groupby("player_id")
        moves = history[history["event"] == event].drop_duplicates("player_id")
        window = (
            window.drop(columns=["cost", "owned", "transfer_share"])
            .join(known[["cost", "owned"]].last(), on="player_id")
            .join(moves.set_index("player_id")["transfer_share"], on="player_id")
        )
        inputs.append(builder.build(window, event))
        keys.append(window[["player_id", "points"]].assign(predicted_at=event))
    return (
        pd.concat(inputs, ignore_index=True),
        pd.concat(keys, ignore_index=True),
    )


def past_samples(season):
    return season_samples(*load_past_season(season))


def train(seasons=PAST_SEASONS):
    with ProcessPoolExecutor() as pool:
        samples = list(pool.map(past_samples, seasons))
    inputs = pd.concat([x for x, _ in samples])
    points = pd.concat([keys["points"] for _, keys in samples])
    # Injuries and rotation make later gameweeks noisier, so learn less from them.
    weights = (
        inputs["gameweeks_ahead"].eq(0).map({True: NEXT_GAMEWEEK_WEIGHT, False: 1})
    )
    return make_model().fit(inputs, points, sample_weight=weights)


def load_model():
    """The trained model, training and saving it the first time."""
    path = model_path()
    if path.exists():
        return joblib.load(path)
    model = train()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model


def upcoming_matches(players, fixtures, events):
    """One row per player for each of their team's matches in `events`."""
    matches = fixtures[fixtures["event"].isin(events)]
    sides = pd.concat(
        [
            pd.DataFrame(
                {
                    "event": matches["event"].astype(int),
                    "team": matches[team],
                    "opponent": matches[opponent],
                    "home": team == "team_h",
                }
            )
            for team, opponent in (("team_h", "team_a"), ("team_a", "team_h"))
        ]
    )
    net_transfers = players["transfers_in_event"] - players["transfers_out_event"]
    squad = pd.DataFrame(
        {
            "player_id": players["id"],
            "team": players["team"],
            "position": players["element_type"].map(POSITIONS),
            "cost": players["now_cost"] / 10,
            "owned": players["selected_by_percent"].astype(float),
            "transfer_share": transfer_share(net_transfers, players["id"] * 0),
        }
    )
    return squad.merge(sides, on="team")


def build_ml_projections(client=None, horizon=5, model=None):
    """Like `projections.build_projections`, with the trained model's predictions."""
    if horizon > MAX_HORIZON:
        raise ValueError(
            f"The ml model looks at most {MAX_HORIZON} gameweeks ahead. "
            "Use --model formula to look further."
        )
    client = client or FPLClient()
    players, teams = client.get_players(), client.get_teams()
    events, fixtures = client.get_events(), client.get_fixtures()
    upcoming = events.loc[events["is_next"], "id"]
    if upcoming.empty:
        raise ValueError("The season has no gameweeks left to project.")
    history = load_history(client, players, fixtures)
    if history.empty:
        raise ValueError(
            "The ml model needs at least one finished gameweek. "
            "Use --model formula until then."
        )

    first = int(upcoming.iloc[0])
    last = min(first + horizon - 1, int(fixtures["event"].max()))
    matches = upcoming_matches(players, fixtures, range(first, last + 1))
    inputs = FeatureBuilder(history, fixtures).build(matches, first)
    model = model or load_model()
    matches["points"] = model.predict(inputs[model.feature_names_in_])
    total = matches.groupby("player_id")["points"].sum()
    soon = matches[matches["event"] == first].groupby("player_id")["points"].sum()
    return projection_table(
        players,
        teams,
        form=players["id"].map(form_scores(history, teams)).fillna(0.0),
        epoints=players["id"].map(total).fillna(0.0) / (last - first + 1),
        next_epoints=players["id"].map(soon).fillna(0.0),
    )


def evaluate(model, history, fixtures, horizon):
    """Score the model beside the simpler methods, gameweek by gameweek."""
    inputs, keys = season_samples(history, fixtures)
    keys["predicted"] = model.predict(inputs)
    keys = keys[inputs["gameweeks_ahead"] < horizon]
    scores = {}
    for event in range(FIRST_EVENT, int(history["event"].max()) - horizon + 2):
        if not (history["event"] == event).any():
            continue
        result = predict(history, fixtures, event, horizon)
        made = keys[keys["predicted_at"] == event].groupby("player_id")["predicted"]
        result["machine learning"] = made.sum().reindex(result.index) / horizon
        scores[event] = score(result)
    return pd.concat(scores, names=["event"]).reset_index()


def main():
    history, fixtures = load_current_season()
    model = load_model()
    for horizon in (1, 5):
        scores = evaluate(model, history, fixtures, horizon).assign(season="current")
        weeks = scores["event"].nunique()
        print(f"\n=== {horizon} gameweek(s) ahead, this season, {weeks} predictions")
        metrics = ["correlation", "error", "bias", "picks"]
        print(scores.groupby("model")[metrics].mean().round(3).to_string())
        for metric in ("correlation", "picks"):
            gaps = compare(scores, metric, "season average").loc[["machine learning"]]
            print(f"\n{metric}: gap to the season average, 95% interval")
            print(gaps.round(3).to_string())


if __name__ == "__main__":
    main()
