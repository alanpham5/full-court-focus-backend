from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from analytics import similarity_scoring, team_report
from analytics.player_profiles import (
    advanced_metrics,
    archetypes,
    features,
    season_similarity,
    similarity,
    similarity_features,
    winning_value,
)
from analytics.player_profiles.advanced_metrics import build_advanced_index
from analytics.player_profiles.season_similarity import build_season_pool, similar_seasons_index
from analytics.player_profiles.winning_value import add_winning_value_columns, build_winning_value_index
from analytics.team_report import build_team_report_index
from config import (
    PLAYER_INDEXES_PATH,
    PLAYER_METADATA_PATH,
    PLAYER_PBP_FEATURES_PATH,
    PLAYER_PROFILES_PATH,
    PLAYER_SEASON_FEATURES_PATH,
    TEAM_FACTORS_PATH,
    TEAMS_PARQUET_PATH,
)
from parquet_io import read_teams_parquet

SIMILAR_PLAYERS_SHOWN = 4
SOURCE_PATHS = (
    PLAYER_SEASON_FEATURES_PATH,
    PLAYER_PBP_FEATURES_PATH,
    PLAYER_METADATA_PATH,
    PLAYER_PROFILES_PATH,
    TEAMS_PARQUET_PATH,
    TEAM_FACTORS_PATH,
    *(
        Path(module.__file__)
        for module in (
            winning_value,
            advanced_metrics,
            season_similarity,
            similarity,
            similarity_features,
            archetypes,
            features,
            similarity_scoring,
            team_report,
        )
    ),
)


def source_fingerprint(paths: tuple[Path, ...] = SOURCE_PATHS) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes() if path.exists() else b"missing")
    return digest.hexdigest()


def read_season_features(path: Path = PLAYER_SEASON_FEATURES_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path, engine="fastparquet")
    except Exception:
        return pd.read_parquet(path)


def read_pbp_features(path: Path = PLAYER_PBP_FEATURES_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["PLAYER_ID", "SEASON"])
    return pd.read_parquet(path)


def player_roles(metadata: dict | None) -> dict[int, str]:
    return {int(pid): entry.get("role") for pid, entry in (metadata or {}).items() if entry.get("role")}


def read_player_roles(path: Path = PLAYER_METADATA_PATH) -> dict[int, str]:
    if not path.exists():
        return {}
    with path.open() as f:
        return player_roles(json.load(f))


def season_value_percentiles(season_features: pd.DataFrame) -> pd.Series:
    values = add_winning_value_columns(season_features)
    keys = pd.to_numeric(values["PLAYER_ID"], errors="coerce").astype(int).astype(str) + "|" + values["SEASON"].astype(str)
    return pd.Series(values["pva_percentile"].to_numpy(), index=keys)


def build_similar_seasons(
    season_features: pd.DataFrame,
    pbp_features: pd.DataFrame,
    roles: dict[int, str],
    k: int = SIMILAR_PLAYERS_SHOWN,
) -> dict[str, list[dict[str, Any]]]:
    if season_features.empty:
        return {}
    pool = build_season_pool(season_features, pbp_features, roles, season_value_percentiles(season_features))
    return similar_seasons_index(pool, k)


def build_team_reports(season_features: pd.DataFrame) -> dict[str, dict[str, Any]]:
    teams = read_teams_parquet(TEAMS_PARQUET_PATH) if TEAMS_PARQUET_PATH.exists() else None
    factors = pd.read_parquet(TEAM_FACTORS_PATH) if TEAM_FACTORS_PATH.exists() else None
    values = add_winning_value_columns(season_features) if not season_features.empty else None
    return build_team_report_index(teams, factors, values)


def build_player_indexes() -> dict[str, Any]:
    season_features = read_season_features()
    return {
        "fingerprint": source_fingerprint(),
        "winning_value": build_winning_value_index(season_features),
        "advanced": build_advanced_index(season_features, read_pbp_features(), read_player_roles()),
        "similar_seasons": build_similar_seasons(season_features, read_pbp_features(), read_player_roles()),
        "team_reports": build_team_reports(season_features),
    }


def write_player_indexes(indexes: dict[str, Any], path: Path = PLAYER_INDEXES_PATH) -> None:
    payload = json.dumps(indexes, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))


def rebuild_player_indexes(path: Path = PLAYER_INDEXES_PATH) -> dict[str, Any]:
    indexes = build_player_indexes()
    write_player_indexes(indexes, path)
    return indexes


def load_player_indexes(path: Path = PLAYER_INDEXES_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    indexes = json.loads(gzip.decompress(path.read_bytes()))
    if indexes.get("fingerprint") != source_fingerprint():
        return None
    return indexes
