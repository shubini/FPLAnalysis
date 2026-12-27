import pytest
import requests

from FPL_Analysis.api import api
from FPL_Analysis.api.api import FPLClient, FPLError


class FakeSession:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        response = requests.Response()
        response.status_code, response._content = reply
        return response


@pytest.fixture
def sleeps(monkeypatch):
    waits = []
    monkeypatch.setattr(api.time, "sleep", waits.append)
    return waits


def make_client(tmp_path, *replies, **kwargs):
    client = FPLClient(cache_dir=tmp_path, **kwargs)
    client.session = FakeSession(*replies)
    return client


def test_retries_temporary_failures_then_succeeds(tmp_path, sleeps):
    client = make_client(
        tmp_path, (503, b""), requests.ConnectionError("down"), (200, b'[{"id": 1}]')
    )
    assert client.get_fixtures()["id"].tolist() == [1]
    assert sleeps == [1, 2]


def test_does_not_retry_permanent_failures(tmp_path, sleeps):
    client = make_client(tmp_path, (404, b""))
    with pytest.raises(FPLError, match="404"):
        client.get_player(1)
    assert sleeps == []


def test_gives_up_after_max_attempts(tmp_path, sleeps):
    client = make_client(tmp_path, (503, b""), (503, b""), max_attempts=2)
    with pytest.raises(FPLError, match="503"):
        client.get_fixtures()


def test_cache_is_reused_until_it_expires(tmp_path):
    client = make_client(tmp_path, (200, b"[]"), (200, b"[]"))
    client.get_fixtures()
    client.get_fixtures()
    assert len(client.session.calls) == 1
    client.cache_ttl = 0
    client.get_fixtures()
    assert len(client.session.calls) == 2


def test_my_team_sends_token_and_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_API_TOKEN", "abc")
    client = make_client(tmp_path, (200, b"{}"))
    client.get_my_team(7)
    assert client.session.calls[0][1] == {"X-Api-Authorization": "Bearer abc"}
    assert list(tmp_path.iterdir()) == []


def test_double_gameweek_splits_points_exactly_and_shares_other_stats(tmp_path):
    body = b"""{"elements": [{"id": 1, "stats": {"minutes": 120, "threat": "8.0"},
      "explain": [
        {"fixture": 5, "stats": [{"identifier": "minutes", "points": 2, "value": 90}]},
        {"fixture": 6, "stats": [{"identifier": "minutes", "points": 1, "value": 30}]}
      ]}]}"""
    rows = make_client(tmp_path, (200, body)).get_gameweek_points(3)
    assert rows["points"].tolist() == [2, 1]
    assert rows["minutes"].tolist() == [90, 30]
    assert rows["threat"].tolist() == [4.0, 4.0]
