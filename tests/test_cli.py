import pandas as pd
import pytest

from FPL_Analysis import cli
from FPL_Analysis.analysis import ml
from FPL_Analysis.api.api import FPLError

TABLE = pd.DataFrame(
    [
        ("Star", "MID", 12.0, 8.0, 5.0, 0.67, "a", None),
        ("Bargain", "MID", 5.0, 6.0, 7.0, 1.20, "a", 100),
        ("Crocked", "MID", 6.0, 7.0, 6.0, 1.17, "d", 75),
        ("Striker", "FWD", 9.0, 4.0, 4.0, 0.44, "s", 0),
    ],
    columns=[
        "name",
        "position",
        "cost",
        "epoints",
        "next_epoints",
        "value",
        "status",
        "chance_next",
    ],
).assign(team="ARS", form=1.0)


def names(**options):
    return cli.rank(TABLE, position="MID", **options)["MID"]["name"].tolist()


def test_sort_filters_and_limit():
    assert names() == ["Star", "Crocked", "Bargain"]
    assert names(sort="value") == ["Bargain", "Crocked", "Star"]
    assert names(sort="next") == ["Bargain", "Crocked", "Star"]
    assert names(max_cost=6.0) == ["Crocked", "Bargain"]
    assert names(fit=True) == ["Star", "Bargain"]
    assert names(top=1) == ["Star"]


def test_prints_every_position_and_doubts(monkeypatch, capsys):
    monkeypatch.setattr(cli, "build_projections", lambda client, horizon: TABLE)
    cli.main(["-m", "formula"])
    output = capsys.readouterr().out
    assert [p for p in cli.POSITIONS.values() if f"\n{p}\n" in output] == [
        "GKP",
        "DEF",
        "MID",
        "FWD",
    ]
    assert "No players match." in output
    assert "doubtful 75%" in output
    assert "suspended 0%" in output
    assert "nan" not in output.lower()


def test_api_failure_is_a_short_message(monkeypatch):
    def fail(client, horizon):
        raise FPLError("down")

    monkeypatch.setattr(cli, "build_projections", fail)
    with pytest.raises(SystemExit, match="fpl-rank: down"):
        cli.main(["-m", "formula"])


@pytest.mark.parametrize("args", [["-n", "0"], ["--horizon", "-1"], ["-p", "XYZ"]])
def test_rejects_bad_options(args):
    with pytest.raises(SystemExit):
        cli.parse_args(args)


def test_ml_is_the_default(monkeypatch, capsys):
    monkeypatch.setattr(ml, "build_ml_projections", lambda client, horizon: TABLE)
    cli.main(["-p", "fwd"])
    assert "Striker" in capsys.readouterr().out
