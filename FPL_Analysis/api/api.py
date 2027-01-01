"""Client for the Fantasy Premier League API."""

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv

BASE_URL = "https://fantasy.premierleague.com/api"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "fpl_analysis"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class FPLError(Exception):
    """The FPL API could not be reached or refused the request."""


class FPLClient:
    """Fetches FPL data, keeping public responses on disk for `cache_ttl` seconds.

    Set `cache_ttl=0` to always fetch fresh data.
    """

    def __init__(
        self, cache_dir=DEFAULT_CACHE_DIR, cache_ttl=3600, timeout=15, max_attempts=5
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_ttl = cache_ttl
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.session = requests.Session()

    def get_players(self):
        return pd.DataFrame(self._get("bootstrap-static/")["elements"])

    def get_teams(self):
        return pd.DataFrame(self._get("bootstrap-static/")["teams"])

    def get_events(self):
        """Gameweeks, with their deadlines and current/next flags."""
        return pd.DataFrame(self._get("bootstrap-static/")["events"])

    def get_fixtures(self):
        return pd.DataFrame(self._get("fixtures/"))

    def get_player(self, player_id):
        """One player's match `history` and upcoming `fixtures`."""
        return self._get(f"element-summary/{player_id}/")

    def get_gameweek_points(self, event):
        """Every player's points and match stats, one row per player per fixture.

        FPL splits points and minutes by fixture but only totals the other stats,
        so in a double gameweek those are shared evenly between the matches.
        """
        rows = []
        for player in self._get(f"event/{event}/live/")["elements"]:
            matches = player["explain"]
            for match in matches:
                rows.append(
                    {
                        **{
                            name: float(value) / len(matches)
                            for name, value in player["stats"].items()
                        },
                        "player_id": player["id"],
                        "event": event,
                        "fixture": match["fixture"],
                        "points": sum(stat["points"] for stat in match["stats"]),
                        "minutes": sum(
                            stat["value"]
                            for stat in match["stats"]
                            if stat["identifier"] == "minutes"
                        ),
                    }
                )
        return pd.DataFrame(
            rows, columns=None if rows else ["player_id", "event", "fixture", "points"]
        )

    def get_my_team(self, entry_id):
        """Your own squad. Needs FPL_API_TOKEN in the environment or .env."""
        load_dotenv(find_dotenv(usecwd=True))
        token = os.environ.get("FPL_API_TOKEN")
        if not token:
            raise FPLError("Set FPL_API_TOKEN in .env to read your own team.")
        if not token.startswith("Bearer "):
            token = f"Bearer {token}"
        # Private data, so never cached.
        return self._fetch(f"my-team/{entry_id}/", {"X-Api-Authorization": token})

    def _get(self, path):
        cache_file = self.cache_dir / f"{path.strip('/').replace('/', '_')}.json"
        try:
            if time.time() - cache_file.stat().st_mtime < self.cache_ttl:
                return json.loads(cache_file.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        data = self._fetch(path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data))
        return data

    def _fetch(self, path, headers=None):
        """GET a path, retrying temporary failures with a doubling wait."""
        url = f"{BASE_URL}/{path}"
        for attempt in range(self.max_attempts):
            if attempt:
                time.sleep(2 ** (attempt - 1))
            try:
                response = self.session.get(url, headers=headers, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as error:
                problem = str(error)
                continue
            if response.ok:
                return response.json()
            problem = f"HTTP {response.status_code}"
            if response.status_code not in RETRY_STATUSES:
                break
        raise FPLError(f"Failed to fetch {url}: {problem}")
