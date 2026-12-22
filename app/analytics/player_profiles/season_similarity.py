from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from analytics.player_profiles.archetypes import assign_player_role, get_player_archetypes
from analytics.player_profiles.features import PLAYSTYLE_METRIC_KEYS
from analytics.player_profiles.similarity import (
    NBA_NBA_ARCHETYPE_BONUS_PER_OVERLAP,
    NBA_NBA_DISPLAY_CEILING,
    NBA_NBA_DISPLAY_GAMMA,
    NBA_NBA_ERA_REWARD,
    NBA_NBA_ERA_TIMESCALE,
    NBA_NBA_ROLE_BONUS,
    NBA_NBA_SIZE_SIGMA,
    _height_inches_array,
    _weight_lbs_array,
)
from analytics.player_profiles.similarity_features import StyleTable, explain_match, season_style_table, style_affinity

SEASON_DISPLAY_NORMALIZER = 1.47
MASS_SIGMA = 36.0
QUERY_BLOCK = 512
CANDIDATE_DEPTH = 24


def _display_score(composite: float) -> float:
    x = max(0.0, min(composite / SEASON_DISPLAY_NORMALIZER, 1.0))
    return round(NBA_NBA_DISPLAY_CEILING * x ** NBA_NBA_DISPLAY_GAMMA, 1)


@dataclass
class SeasonPool:
    player_ids: np.ndarray
    seasons: np.ndarray
    names: np.ndarray
    in_pool: np.ndarray
    heights: np.ndarray
    weights: np.ndarray
    years: np.ndarray
    roles: np.ndarray
    archetypes: np.ndarray
    style: StyleTable
    style_rows: np.ndarray
    row_of: dict[tuple[int, str], int]


def _prepared_season(frame: pd.DataFrame) -> pd.DataFrame:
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
    return frame


def _archetype_matrix(archetypes: pd.Series) -> np.ndarray:
    sets = [frozenset(str(a) for a in (arch or [])) for arch in archetypes]
    vocabulary = sorted(set().union(*sets)) if sets else []
    column = {name: k for k, name in enumerate(vocabulary)}
    matrix = np.zeros((len(sets), len(vocabulary)), dtype=float)
    for i, names in enumerate(sets):
        for name in names:
            matrix[i, column[name]] = 1.0
    return matrix


def build_season_pool(
    season_features: pd.DataFrame,
    pbp_features: pd.DataFrame,
    roles: dict[int, str],
    value_percentile: pd.Series,
) -> SeasonPool:
    frame = pd.concat(
        [_prepared_season(group) for _, group in season_features.groupby(season_features["SEASON"].astype(str))],
        ignore_index=True,
    )
    seasons = frame["SEASON"].astype(str).to_numpy()
    style = season_style_table(season_features, pbp_features, roles, value_percentile)
    style_index = style.row_of()
    keys = frame["player_id"].astype(str) + "|" + frame["SEASON"].astype(str)
    style_rows = keys.map(style_index).to_numpy(dtype=int)
    return SeasonPool(
        player_ids=frame["player_id"].to_numpy(dtype=int),
        seasons=seasons,
        names=frame["player_name"].to_numpy(),
        in_pool=style.in_rotation[style_rows],
        heights=_height_inches_array(frame),
        weights=_weight_lbs_array(frame),
        years=np.array([int(s[:4]) for s in seasons], dtype=float),
        roles=frame["role"].astype(str).to_numpy(),
        archetypes=_archetype_matrix(frame["archetypes"]),
        style=style,
        style_rows=style_rows,
        row_of={(int(pid), str(season)): i for i, (pid, season) in enumerate(zip(frame["player_id"], seasons))},
    )


def _composite(pool: SeasonPool, rows: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    style = style_affinity(pool.style, pool.style_rows[rows], pool.style_rows[candidates])
    size = np.exp(-((pool.heights[rows][:, None] - pool.heights[candidates][None, :]) ** 2) / (2.0 * NBA_NBA_SIZE_SIGMA ** 2))
    mass = np.exp(-((pool.weights[rows][:, None] - pool.weights[candidates][None, :]) ** 2) / (2.0 * MASS_SIGMA ** 2))
    gap = np.abs(pool.years[rows][:, None] - pool.years[candidates][None, :])
    era = 1.0 + NBA_NBA_ERA_REWARD * (1.0 - np.exp(-gap / NBA_NBA_ERA_TIMESCALE))
    role = 1.0 + (NBA_NBA_ROLE_BONUS - 1.0) * (pool.roles[rows][:, None] == pool.roles[candidates][None, :])
    archetype = 1.0 + NBA_NBA_ARCHETYPE_BONUS_PER_OVERLAP * (pool.archetypes[rows] @ pool.archetypes[candidates].T)
    scores = style * (size * mass) ** 0.25 * era * role * archetype
    return np.where(pool.player_ids[rows][:, None] == pool.player_ids[candidates][None, :], -np.inf, scores)


def _picks(pool: SeasonPool, i: int, candidates: np.ndarray, scores: np.ndarray, k: int) -> list[dict[str, Any]]:
    depth = min(len(scores), max(CANDIDATE_DEPTH, 6 * k))
    top = np.argpartition(-scores, depth - 1)[:depth]
    picked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position in top[np.argsort(-scores[top])]:
        if not np.isfinite(scores[position]) or len(picked) >= k:
            break
        j = int(candidates[position])
        other = int(pool.player_ids[j])
        if other in seen:
            continue
        seen.add(other)
        picked.append(
            {
                "player_id": other,
                "player_name": str(pool.names[j]),
                "similarity_score": _display_score(float(scores[position])),
                "career_span": str(pool.seasons[j]),
                "season": str(pool.seasons[j]),
                "explanation": explain_match(pool.style, int(pool.style_rows[i]), int(pool.style_rows[j])),
            }
        )
    return picked


def similar_seasons_index(pool: SeasonPool, k: int = 4) -> dict[str, list[dict[str, Any]]]:
    candidates = np.where(pool.in_pool)[0]
    out: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(pool.player_ids), QUERY_BLOCK):
        rows = np.arange(start, min(start + QUERY_BLOCK, len(pool.player_ids)))
        scores = _composite(pool, rows, candidates)
        for offset, i in enumerate(rows):
            out[f"{int(pool.player_ids[i])}|{pool.seasons[i]}"] = _picks(pool, int(i), candidates, scores[offset], k)
    return out


def similar_player_seasons(pool: SeasonPool, player_id: int, season: str, k: int = 4) -> list[dict[str, Any]]:
    i = pool.row_of.get((int(player_id), str(season)))
    if i is None:
        return []
    candidates = np.where(pool.in_pool)[0]
    return _picks(pool, i, candidates, _composite(pool, np.array([i]), candidates)[0], k)
