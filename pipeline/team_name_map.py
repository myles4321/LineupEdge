"""
Resolve a football-data.org team name to a team_id in our database.

football-data.org returns verbose names like "Arsenal FC", "Wolverhampton
Wanderers FC", "Brighton & Hove Albion FC". Our DB (populated from
API-Football) uses short names: "Arsenal", "Wolves", "Brighton".

Resolution strategy (in order):
  1. Exact match on our canonical name
  2. Lookup in KNOWN_MAPPINGS — hardcoded for all names that diverge
  3. Fuzzy match using shortName (e.g. "Arsenal") when provided
  4. difflib.get_close_matches on the DB team list as a final fallback

Usage:
    from pipeline.team_name_map import resolve_fd_team
    team_id, canonical_name = resolve_fd_team("Wolverhampton Wanderers FC", engine)
"""

import difflib
import logging

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# Mapping: football-data.org full name → our DB canonical name
# Only entries that DON'T match via simple "strip FC/AFC" logic
KNOWN_MAPPINGS: dict[str, str] = {
    "Wolverhampton Wanderers FC": "Wolves",
    "Tottenham Hotspur FC":        "Tottenham",
    "West Ham United FC":          "West Ham",
    "Manchester City FC":          "Manchester City",
    "Manchester United FC":        "Manchester United",
    "Newcastle United FC":         "Newcastle",
    "Sheffield United FC":         "Sheffield Utd",
    "Nottingham Forest FC":        "Nottingham Forest",
    "Brighton & Hove Albion FC":   "Brighton",
    "Crystal Palace FC":           "Crystal Palace",
    "Aston Villa FC":              "Aston Villa",
    "Leicester City FC":           "Leicester",
    "Ipswich Town FC":             "Ipswich",
    "Luton Town FC":               "Luton",
    "Leeds United FC":             "Leeds",
    # shortName variants (fallback for when name resolution strips FC)
    "Wolverhampton Wanderers":     "Wolves",
    "Tottenham Hotspur":           "Tottenham",
    "West Ham United":             "West Ham",
    "Newcastle United":            "Newcastle",
    "Sheffield United":            "Sheffield Utd",
    "Brighton & Hove Albion":      "Brighton",
    "Leicester City":              "Leicester",
    "Ipswich Town":                "Ipswich",
    "Luton Town":                  "Luton",
    "Leeds United":                "Leeds",
    "Aston Villa":                 "Aston Villa",
}


def _strip_suffixes(name: str) -> str:
    """Remove common legal suffixes that differ between data sources."""
    for suffix in (" FC", " AFC", " F.C.", " A.F.C.", " City FC", " United FC"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip()


def resolve_fd_team(
    fd_name: str,
    engine: Engine,
    fd_short_name: str | None = None,
) -> tuple[int, str] | None:
    """Return (team_id, canonical_name) for a football-data.org team name.

    Returns None if the team cannot be matched — e.g. a newly promoted side
    not in our historical dataset. Callers should skip that fixture gracefully.

    Args:
        fd_name:       Full name from football-data.org, e.g. "Arsenal FC"
        engine:        SQLAlchemy engine connected to the edge DB
        fd_short_name: Optional short name from the API, e.g. "Arsenal"
    """
    # Load all DB teams once per call (small table, cached by caller if needed)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT team_id, name FROM teams ORDER BY name")).fetchall()
    db_teams: dict[str, int] = {row[1]: row[0] for row in rows}

    def _lookup(candidate: str) -> tuple[int, str] | None:
        if candidate in db_teams:
            return db_teams[candidate], candidate
        return None

    # 1. Known mapping
    if fd_name in KNOWN_MAPPINGS:
        canonical = KNOWN_MAPPINGS[fd_name]
        result = _lookup(canonical)
        if result:
            return result

    # 2. Exact match (e.g. fd_name is already "Arsenal")
    result = _lookup(fd_name)
    if result:
        return result

    # 3. Strip FC/AFC suffixes and try again
    stripped = _strip_suffixes(fd_name)
    if stripped in KNOWN_MAPPINGS:
        canonical = KNOWN_MAPPINGS[stripped]
        result = _lookup(canonical)
        if result:
            return result
    result = _lookup(stripped)
    if result:
        return result

    # 4. Try the shortName provided by the API (often already matches)
    if fd_short_name:
        result = _lookup(fd_short_name)
        if result:
            return result
        stripped_short = _strip_suffixes(fd_short_name)
        result = _lookup(stripped_short)
        if result:
            return result

    # 5. Fuzzy match as last resort (cutoff=0.7 avoids false positives)
    candidates = list(db_teams.keys())
    probe = stripped or fd_name
    close = difflib.get_close_matches(probe, candidates, n=1, cutoff=0.7)
    if close:
        matched = close[0]
        logger.warning(
            "Fuzzy-matched '%s' → '%s' (check this is correct!)", fd_name, matched,
        )
        return db_teams[matched], matched

    logger.warning(
        "Could not resolve team '%s' to any team in our DB — "
        "this is likely a newly promoted side not in our 2022-2024 dataset. "
        "Skipping fixture.", fd_name,
    )
    return None
