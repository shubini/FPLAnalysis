"""The `fpl-rank` command: print the best players by expected points."""

import argparse
import sys

import pandas as pd

from FPL_Analysis.analysis.projections import POSITIONS, build_projections
from FPL_Analysis.api.api import FPLClient, FPLError

SORT_COLUMNS = {
    "epoints": "epoints",
    "next": "next_epoints",
    "value": "value",
    "form": "form",
}
STATUS_LABELS = {
    "d": "doubtful",
    "i": "injured",
    "s": "suspended",
    "u": "unavailable",
    "n": "ineligible",
}


def positive_int(text):
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="fpl-rank", description="Rank FPL players by expected points."
    )
    parser.add_argument(
        "-p",
        "--position",
        type=str.upper,
        choices=POSITIONS.values(),
        help="show one position (default: all four)",
    )
    parser.add_argument(
        "-c", "--max-cost", type=float, help="highest price in £m, e.g. 7.5"
    )
    parser.add_argument(
        "-s",
        "--sort",
        choices=SORT_COLUMNS,
        default="epoints",
        help="epoints: per gameweek over the horizon (default); next: next gameweek "
        "only; value: epoints per £m; form: recent form",
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=["formula", "ml"],
        default="ml",
        help="ml: machine learning trained on the last five seasons (default); "
        "formula: form times fixtures",
    )
    parser.add_argument(
        "-n",
        "--top",
        type=positive_int,
        default=10,
        help="players per position (default: 10)",
    )
    parser.add_argument(
        "--horizon",
        type=positive_int,
        default=5,
        help="gameweeks to look ahead (default: 5, which is also the most for ml)",
    )
    parser.add_argument(
        "--fit", action="store_true", help="hide players with an injury or other doubt"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="ignore data cached in the last hour"
    )
    return parser.parse_args(argv)


def is_fit(table):
    return table["status"].eq("a") & table["chance_next"].fillna(100).eq(100)


def rank(table, position=None, max_cost=None, sort="epoints", top=10, fit=False):
    """The best `top` players in each position, as {position: table}."""
    if max_cost is not None:
        table = table[table["cost"] <= max_cost]
    if fit:
        table = table[is_fit(table)]
    table = table.sort_values(SORT_COLUMNS[sort], ascending=False)
    wanted = [position] if position else POSITIONS.values()
    return {p: table[table["position"] == p].head(top) for p in wanted}


def availability(player):
    """Blank when fit, otherwise the problem and FPL's chance of playing."""
    label = STATUS_LABELS.get(player["status"], "")
    chance = player["chance_next"]
    if pd.isna(chance) or chance == 100:
        return label
    return f"{label} {chance:.0f}%".strip()


def format_table(table):
    shown = pd.DataFrame(
        {
            "Player": table["name"],
            "Team": table["team"],
            "£m": table["cost"].map("{:.1f}".format),
            "Form": table["form"].map("{:.2f}".format),
            "Exp/GW": table["epoints"].map("{:.2f}".format),
            "Next GW": table["next_epoints"].map("{:.2f}".format),
            "Value": table["value"].map("{:.2f}".format),
            "Doubt": [availability(row) for _, row in table.iterrows()],
        }
    )
    return shown.to_string(index=False)


def main(argv=None):
    args = parse_args(argv)
    client = FPLClient(cache_ttl=0) if args.refresh else FPLClient()
    try:
        if args.model == "ml":
            # Imported here because loading scikit-learn is slow.
            from FPL_Analysis.analysis.ml import build_ml_projections as build
        else:
            build = build_projections
        table = build(client, horizon=args.horizon)
    except (FPLError, ValueError) as error:
        sys.exit(f"fpl-rank: {error}")
    groups = rank(table, args.position, args.max_cost, args.sort, args.top, args.fit)
    for position, players in groups.items():
        print(f"\n{position}")
        print("No players match." if players.empty else format_table(players))
