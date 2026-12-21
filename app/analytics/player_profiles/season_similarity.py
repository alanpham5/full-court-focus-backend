from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analytics.player_profiles.archetypes import assign_player_role, get_player_archetypes
from analytics.player_profiles.features import PLAYSTYLE_METRIC_KEYS, STYLE_FEATURES
from analytics.player_profiles.similarity import (
    NBA_NBA_ARCHETYPE_BONUS_PER_OVERLAP,
    NBA_NBA_CALIBER_SIGMA,
    NBA_NBA_DISPLAY_CEILING,
    NBA_NBA_DISPLAY_GAMMA,
    NBA_NBA_ERA_REWARD,
    NBA_NBA_ERA_TIMESCALE,
    NBA_NBA_PLAYSTYLE_BANDWIDTH,
    NBA_NBA_PLAYSTYLE_FEATURES,
    NBA_NBA_PLAYSTYLE_WEIGHTS,
    NBA_NBA_ROLE_BONUS,
    NBA_NBA_SIZE_SIGMA,
    SHOT_PROFILE_FEATURES,
    SHOT_PROFILE_WEIGHT,
    _caliber_array,
    _height_inches_array,
    _percentile_matrix,
    _weight_lbs_array,
    attach_shot_profile,
    explain_similarity,
)

ROTATION_MINUTES = 1000.0
FULL_SEASON_LEADER_MINUTES = 2000.0
SEASON_DISPLAY_NORMALIZER = 1.5


def _display_score(composite: float) -> float:
    x = max(0.0, min(composite / SEASON_DISPLAY_NORMALIZER, 1.0))
    return round(NBA_NBA_DISPLAY_CEILING * x ** NBA_NBA_DISPLAY_GAMMA, 1)


@dataclass
class SeasonPool:
    player_ids: np.ndarray
    seasons: np.ndarray
    names: np.ndarray
    in_pool: np.ndarray
    matrix: np.ndarray
    heights: np.ndarray
    weights: np.ndarray
    caliber: np.ndarray
    years: np.ndarray
    roles: np.ndarray
    archetypes: list[frozenset[str]]
    features: pd.DataFrame
    row_of: dict[tuple[int, str], int]


def _prepared_season(frame: pd.DataFrame, season: str) -> pd.DataFrame:
    frame = frame.reset_index(drop=True).copy()
    frame["player_id"] = pd.to_numeric(frame["PLAYER_ID"], errors="coerce").fillna(0).astype(int)
    frame["player_name"] = frame["PLAYER_NAME"].astype(str)
    frame["height"] = frame["HEIGHT"]
    frame["weight"] = frame["WEIGHT"]
    for key in PLAYSTYLE_METRIC_KEYS:
        if f"{key}_pctile" in frame.columns:
            frame[f"{key}_global_pctile"] = frame[f"{key}_pctile"]
    frame["role"] = frame.apply(assign_player_role, axis=1)
    frame["archetypes"] = frame.apply(get_player_archetypes, axis=1)
    return attach_shot_profile(frame, season)


def _rotation(frame: pd.DataFrame) -> np.ndarray:
    minutes = pd.to_numeric(frame["MIN"], errors="coerce").fillna(0.0)
    progress = min(1.0, float(minutes.max()) / FULL_SEASON_LEADER_MINUTES) if len(minutes) else 1.0
    return (minutes >= ROTATION_MINUTES * progress).to_numpy()


def build_season_pool(season_features: pd.DataFrame) -> SeasonPool:
    weights = np.concatenate([NBA_NBA_PLAYSTYLE_WEIGHTS, np.full(len(SHOT_PROFILE_FEATURES), SHOT_PROFILE_WEIGHT)])
    parts = []
    for season, group in season_features.groupby(season_features["SEASON"].astype(str)):
        frame = _prepared_season(group, season)
        parts.append(
            {
                "frame": frame,
                "season": season,
                "matrix": _percentile_matrix(frame, NBA_NBA_PLAYSTYLE_FEATURES + SHOT_PROFILE_FEATURES) * weights,
                "caliber": _caliber_array(frame),
                "rotation": _rotation(frame),
            }
        )
    frame = pd.concat([p["frame"] for p in parts], ignore_index=True)
    seasons = np.concatenate([np.full(len(p["frame"]), p["season"]) for p in parts])
    feature_cols = [c for c in STYLE_FEATURES if c in frame.columns]
    return SeasonPool(
        player_ids=frame["player_id"].to_numpy(dtype=int),
        seasons=seasons,
        names=frame["player_name"].to_numpy(),
        in_pool=np.concatenate([p["rotation"] for p in parts]),
        matrix=np.vstack([p["matrix"] for p in parts]),
        heights=_height_inches_array(frame),
        weights=_weight_lbs_array(frame),
        caliber=np.concatenate([p["caliber"] for p in parts]),
        years=np.array([int(s[:4]) for s in seasons], dtype=float),
        roles=frame["role"].astype(str).to_numpy(),
        archetypes=[frozenset(str(a) for a in (arch or [])) for arch in frame["archetypes"]],
        features=frame[feature_cols].reset_index(drop=True),
        row_of={(int(pid), str(season)): i for i, (pid, season) in enumerate(zip(frame["player_id"], seasons))},
    )


def _composite_row(pool: SeasonPool, i: int) -> np.ndarray:
    diff = pool.matrix - pool.matrix[i]
    playstyle = np.exp(-np.sqrt((diff ** 2).sum(axis=1)) / NBA_NBA_PLAYSTYLE_BANDWIDTH)
    size = np.exp(-((pool.heights - pool.heights[i]) ** 2) / (2.0 * NBA_NBA_SIZE_SIGMA ** 2))
    mass = np.exp(-((pool.weights - pool.weights[i]) ** 2) / (2.0 * 36.0 ** 2))
    caliber = np.exp(-((pool.caliber - pool.caliber[i]) ** 2) / (2.0 * NBA_NBA_CALIBER_SIGMA ** 2))
    era = 1.0 + NBA_NBA_ERA_REWARD * (1.0 - np.exp(-np.abs(pool.years - pool.years[i]) / NBA_NBA_ERA_TIMESCALE))
    role = 1.0 + (NBA_NBA_ROLE_BONUS - 1.0) * (pool.roles == pool.roles[i])
    own = pool.archetypes[i]
    overlap = np.array([len(own & other) for other in pool.archetypes], dtype=float) if own else np.zeros(len(pool.archetypes))
    archetype = 1.0 + NBA_NBA_ARCHETYPE_BONUS_PER_OVERLAP * overlap
    return playstyle * (size * mass) ** 0.25 * caliber * era * role * archetype


def similar_player_seasons(pool: SeasonPool, player_id: int, season: str, k: int = 4) -> list[dict[str, Any]]:
    i = pool.row_of.get((int(player_id), str(season)))
    if i is None:
        return []
    scores = np.where(pool.in_pool & (pool.player_ids != int(player_id)), _composite_row(pool, i), -np.inf)
    picked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for j in np.argsort(scores)[::-1]:
        if not np.isfinite(scores[j]) or len(picked) >= k:
            break
        other = int(pool.player_ids[j])
        if other in seen:
            continue
        seen.add(other)
        picked.append(
            {
                "player_id": other,
                "player_name": str(pool.names[j]),
                "similarity_score": _display_score(float(scores[j])),
                "career_span": str(pool.seasons[j]),
                "season": str(pool.seasons[j]),
                "explanation": explain_similarity(pool.features.loc[i], pool.features.loc[j]),
            }
        )
    return picked
