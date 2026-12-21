"""
Thin HTTP client for the football-data.org v4 API (free tier).

Free tier limits:
  - 10 requests / minute
  - No daily cap
  - Premier League (PL) fixtures, results, standings included

Authentication:
  Set FOOTBALL_DATA_KEY in your .env file.
  Register free at https://www.football-data.org/client/register

Usage:
    from pipeline.football_data_client import FDClient
    client = FDClient()
    upcoming = client.get_upcoming_fixtures(n=10)
    result   = client.get_match_result(486551)
"""

import logging
import os
import pathlib
import time

import requests
from dotenv import load_dotenv

load_dotenv(pathlib.Path(__file__).parent.parent / ".env")

logger = logging.getLogger(__name__)

_BASE_URL      = "https://api.football-data.org/v4"
_COMPETITION   = "PL"           # Premier League
_REQUEST_DELAY = 7.0            # seconds — keeps us safely under 10 req/min


class FDAuthError(Exception):
    """Raised when FOOTBALL_DATA_KEY is missing or rejected."""


class FDClient:
    """football-data.org v4 REST client with built-in rate limiting."""

    def __init__(self) -> None:
        key = os.environ.get("FOOTBALL_DATA_KEY", "").strip()
        if not key:
            raise FDAuthError(
                "FOOTBALL_DATA_KEY is not set.\n"
                "Register free at https://www.football-data.org/client/register\n"
                "then add  FOOTBALL_DATA_KEY=your_key  to your .env file."
            )
        self._session = requests.Session()
        self._session.headers.update({
            "X-Auth-Token": key,
            "Accept":       "application/json",
        })

    # ── Low-level request ──────────────────────────────────────────────────────

    def _get(self, path: str, params: dict | None = None) -> dict:
        """GET {BASE_URL}{path}. Sleeps _REQUEST_DELAY seconds before each call."""
        time.sleep(_REQUEST_DELAY)
        url = f"{_BASE_URL}{path}"
        logger.debug("GET %s  params=%s", url, params)
        response = self._session.get(url, params=params, timeout=30)

        if response.status_code == 429:
            # Rate-limited — wait 65 s and retry once
            logger.warning("Rate-limited by football-data.org — waiting 65 s then retrying.")
            time.sleep(65)
            response = self._session.get(url, params=params, timeout=30)

        response.raise_for_status()
        return response.json()

    # ── Public helpers ─────────────────────────────────────────────────────────

    def get_upcoming_fixtures(self, n: int = 10) -> list[dict]:
        """Return the next N scheduled Premier League matches.

        Each match dict contains:
            id        — football-data.org match ID (use as fixture_id)
            utcDate   — ISO-8601 kick-off time in UTC
            matchday  — gameweek number
            homeTeam  — {"id": ..., "name": "Arsenal FC", "shortName": "Arsenal"}
            awayTeam  — {"id": ..., "name": "Chelsea FC",  "shortName": "Chelsea"}
            status    — "SCHEDULED"
        """
        data    = self._get(f"/competitions/{_COMPETITION}/matches", params={"status": "SCHEDULED"})
        matches = data.get("matches", [])
        logger.info("football-data.org: %d upcoming PL fixtures available.", len(matches))
        return matches[:n]

    def get_match_result(self, match_id: int) -> dict | None:
        """Fetch a single match. Returns the match dict if FINISHED, else None.

        The returned dict contains:
            id     — match ID
            status — "FINISHED"
            score  — {"fullTime": {"home": 2, "away": 1}}
        """
        data = self._get(f"/matches/{match_id}")
        # The v4 API returns the match object at the top level (not nested)
        status = data.get("status")
        if status == "FINISHED":
            return data
        logger.debug("Match %d status=%s — not finished yet.", match_id, status)
        return None
