"""League tables as they stood at any point in a season."""

import numpy as np
import pandas as pd


def league_table(fixtures, before_event):
    """Teams with their league position just before a gameweek."""
    played = fixtures[fixtures["event"] < before_event]
    home, away = played["team_h_score"], played["team_a_score"]
    sides = pd.concat(
        [
            pd.DataFrame({"id": played["team_h"], "scored": home, "conceded": away}),
            pd.DataFrame({"id": played["team_a"], "scored": away, "conceded": home}),
        ]
    )
    margin = sides["scored"] - sides["conceded"]
    sides["points"] = np.select([margin > 0, margin == 0], [3, 1], 0)
    sides["margin"] = margin
    table = sides.groupby("id")[["points", "margin", "scored"]].sum()
    table = table.reindex(pd.unique(fixtures["team_h"]), fill_value=0).sort_values(
        ["points", "margin", "scored"], ascending=False
    )
    return pd.DataFrame({"id": table.index, "position": range(1, len(table) + 1)})
