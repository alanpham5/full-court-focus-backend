from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from analytics.player_profiles.similarity_features import career_style_table, explain_match, style_affinity

NBA_NBA_ARCHETYPE_BONUS_PER_OVERLAP = 0.18
NBA_NBA_SIZE_SIGMA = 12.0
NBA_NBA_ROLE_BONUS = 1.07
NBA_NBA_ERA_REWARD = 0.10
NBA_NBA_ERA_TIMESCALE = 14.0
NBA_NBA_MASS_SIGMA = 36.0

NBA_NBA_DISPLAY_CEILING = 78.0
NBA_NBA_DISPLAY_NORMALIZER = 1.19
NBA_NBA_DISPLAY_GAMMA = 2.0


def _nba_nba_display_score(composite: float) -> float:
    x = max(0.0, min(float(composite) / NBA_NBA_DISPLAY_NORMALIZER, 1.0))
    return round(NBA_NBA_DISPLAY_CEILING * (x ** NBA_NBA_DISPLAY_GAMMA), 1)


def _height_inches_array(career_df: pd.DataFrame) -> np.ndarray:
    from analytics.player_profiles.features import height_to_inches
    h = career_df["height"].apply(height_to_inches).to_numpy(dtype=float, copy=True)
    mean_h = h[h > 0].mean() if (h > 0).any() else 78.0
    h[h == 0] = mean_h
    return h


def _weight_lbs_array(career_df: pd.DataFrame) -> np.ndarray:
    from analytics.player_profiles.features import clean_weight_to_float
    w = career_df["weight"].apply(lambda v: clean_weight_to_float(v, 215.0)).to_numpy(dtype=float, copy=True)
    mean_w = w[w > 0].mean() if (w > 0).any() else 215.0
    w[w == 0] = mean_w
    return w


def build_similarity_embeddings(
    career_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    *,
    n_components: int = 12,
) -> tuple[pd.DataFrame, PCA | None]:
    features = [c for c in feature_df.columns if c != "player_id"]
    ids = feature_df["player_id"].astype(int).to_numpy()
    X = feature_df[features].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if X.shape[0] < 3 or X.shape[1] < 2:
        emb = pd.DataFrame({"player_id": ids})
        for i in range(min(X.shape[1], n_components)):
            emb[f"component_{i + 1}"] = X[:, i]
        return emb, None

    comps = min(n_components, X.shape[0] - 1, X.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pca = PCA(n_components=comps, svd_solver="full", random_state=7)
        Z = pca.fit_transform(X)
    emb = pd.DataFrame(Z, columns=[f"component_{i + 1}" for i in range(comps)])
    emb.insert(0, "player_id", ids)
    return emb, pca


def _parse_start_year(season_str: Any) -> int:
    if pd.isna(season_str) or not season_str:
        return 2010
    try:
        return int(str(season_str).split("-", 1)[0])
    except Exception:
        return 2010


def career_value_percentiles(season_features: pd.DataFrame) -> pd.Series:
    from analytics.player_profiles.winning_value import build_winning_value_index

    careers = build_winning_value_index(season_features).get("careers", {})
    return pd.Series({pid: entry["possession_value"]["percentile"] for pid, entry in careers.items()}, dtype=float)


def _archetype_overlap(archetypes: pd.Series) -> np.ndarray:
    sets = [
        {str(x) for x in a} if isinstance(a, (list, tuple, np.ndarray)) else ({str(a)} if a else set())
        for a in archetypes
    ]
    vocabulary = sorted(set().union(*sets)) if sets else []
    column = {name: k for k, name in enumerate(vocabulary)}
    matrix = np.zeros((len(sets), len(vocabulary)), dtype=float)
    for i, names in enumerate(sets):
        for name in names:
            matrix[i, column[name]] = 1.0
    return matrix @ matrix.T


def career_roles(career_df: pd.DataFrame) -> dict[int, str]:
    if "role" not in career_df.columns:
        return {}
    return {int(pid): str(role) for pid, role in zip(career_df["player_id"], career_df["role"])}


def build_career_similarity_index(
    career_df: pd.DataFrame,
    season_features: pd.DataFrame,
    pbp_features: pd.DataFrame,
    roles: dict[int, str],
    *,
    k: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    if career_df.empty:
        return {}
    career = career_df.reset_index(drop=True)
    player_ids = career["player_id"].astype(int).to_numpy()
    n = len(player_ids)
    if n < 2:
        return {str(int(pid)): [] for pid in player_ids}

    style = career_style_table(career, season_features, pbp_features, roles, career_value_percentiles(season_features))
    everyone = np.arange(n)
    heights = _height_inches_array(career)
    weights = _weight_lbs_array(career)
    years = np.array([_parse_start_year(s) for s in career["first_season"].tolist()], dtype=float)
    roles_array = career.get("role", pd.Series([""] * n)).astype(str).to_numpy()

    size = np.exp(-((heights[:, None] - heights[None, :]) ** 2) / (2.0 * NBA_NBA_SIZE_SIGMA ** 2))
    mass = np.exp(-((weights[:, None] - weights[None, :]) ** 2) / (2.0 * NBA_NBA_MASS_SIGMA ** 2))
    era = 1.0 + NBA_NBA_ERA_REWARD * (1.0 - np.exp(-np.abs(years[:, None] - years[None, :]) / NBA_NBA_ERA_TIMESCALE))
    role = 1.0 + (NBA_NBA_ROLE_BONUS - 1.0) * (roles_array[:, None] == roles_array[None, :])
    archetype = 1.0 + NBA_NBA_ARCHETYPE_BONUS_PER_OVERLAP * _archetype_overlap(career.get("archetypes", pd.Series([[]] * n)))
    composite = style_affinity(style, everyone, everyone) * (size * mass) ** 0.25 * era * role * archetype
    np.fill_diagonal(composite, -np.inf)

    names = career["player_name"].astype(str).to_numpy()
    spans = career.get("career_span", pd.Series([""] * n)).astype(str).to_numpy()
    out: dict[str, list[dict[str, Any]]] = {}
    for i, pid in enumerate(player_ids):
        order = np.argsort(composite[i])[::-1][:k]
        out[str(int(pid))] = [
            {
                "player_id": int(player_ids[j]),
                "player_name": str(names[j]),
                "similarity_score": _nba_nba_display_score(float(composite[i, j])),
                "career_span": str(spans[j]),
                "explanation": explain_match(style, i, int(j)),
            }
            for j in order
        ]
    return out
