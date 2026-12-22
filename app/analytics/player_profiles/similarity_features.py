from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analytics.player_profiles.advanced_metrics import _career_frame, _season_progress_mask, build_advanced_frame

BOX_FEATURES = {
    "pts_per36": 1.0,
    "reb_per36": 1.9,
    "ast_per36": 1.7,
    "blk_per36": 1.6,
    "stl_per36": 1.2,
    "tov_per36": 0.5,
    "fg3a_rate": 1.9,
    "fta_rate": 1.1,
    "ts_pct": 0.7,
    "efg_pct": 0.6,
    "ast_pct": 2.1,
    "mpg": 0.6,
}
SHOT_FEATURES = ("rim_rate", "midrange_rate", "short_mid_rate", "unassisted_fgm_pct", "fastbreak_pts_pct")
SHOT_WEIGHT_COLUMN = {"unassisted_fgm_pct": "scoring_fgm", "fastbreak_pts_pct": "scoring_fgm"}
ADVANCED_GROUPS = {
    "creation": ("usage", "self_created"),
    "rebounding": ("offensive_rebound_rate", "defensive_rebound_rate"),
    "defense": ("rim_points_saved", "deflections", "charges"),
    "passing": ("hockey_assists",),
}
TRACKING_FEATURES = ("drives_per36", "drib_per_touch", "pull_up_share", "touches_per36", "screen_assists_per36", "corner3_share")
PLAY_TYPES = ("postup", "isolation", "prballhandler", "prrollman", "spotup", "transition", "cut", "offscreen", "handoff", "offrebound")

GROUP_WEIGHTS = {
    "box": 1.0,
    "shot": 1.0,
    "creation": 1.0,
    "rebounding": 1.5,
    "defense": 1.0,
    "passing": 1.0,
    "tracking": 1.0,
    "play_types": 1.0,
}
REFERENCE_SQUARED_WEIGHT = float(sum(w * w for w in BOX_FEATURES.values()) + len(SHOT_FEATURES))
PLAYSTYLE_BANDWIDTH = 2.2
CALIBER_SIGMA = 0.55
NEUTRAL_CALIBER = 0.5

EXPLANATION_GROUPS = {
    "scoring volume": ("box_pts_per36", "box_mpg", "adv_usage"),
    "shot creation": ("adv_self_created", "shot_unassisted_fgm_pct", "trk_drives_per36", "trk_pull_up_share"),
    "passing": ("box_ast_per36", "box_ast_pct", "adv_hockey_assists"),
    "shot diet": ("box_fg3a_rate", "box_fta_rate", "shot_rim_rate", "shot_midrange_rate", "shot_short_mid_rate", "trk_corner3_share"),
    "efficiency": ("box_ts_pct", "box_efg_pct"),
    "play types": tuple(f"pt_{name}" for name in PLAY_TYPES),
    "rebounding": ("box_reb_per36", "adv_offensive_rebound_rate", "adv_defensive_rebound_rate"),
    "defense": ("box_stl_per36", "box_blk_per36", "adv_rim_points_saved", "adv_deflections", "adv_charges"),
    "ball handling": ("trk_touches_per36", "trk_drib_per_touch", "box_tov_per36"),
}


def feature_groups() -> dict[str, list[str]]:
    return {
        "box": [f"box_{name}" for name in BOX_FEATURES],
        "shot": [f"shot_{name}" for name in SHOT_FEATURES],
        **{group: [f"adv_{key}" for key in keys] for group, keys in ADVANCED_GROUPS.items()},
        "tracking": [f"trk_{name}" for name in TRACKING_FEATURES],
        "play_types": [f"pt_{name}" for name in PLAY_TYPES],
    }


FEATURE_COLUMNS = [column for columns in feature_groups().values() for column in columns]


def feature_weights(group_weights: dict[str, float] | None = None) -> pd.Series:
    group_weights = {**GROUP_WEIGHTS, **(group_weights or {})}
    weights = {}
    for group, columns in feature_groups().items():
        for column in columns:
            base = BOX_FEATURES[column.removeprefix("box_")] if group == "box" else 1.0
            weights[column] = base * group_weights[group]
    return pd.Series(weights)


FEATURE_WEIGHTS = feature_weights().reindex(FEATURE_COLUMNS).to_numpy(dtype=float)


@dataclass
class StyleTable:
    keys: np.ndarray
    values: np.ndarray
    present: np.ndarray
    caliber: np.ndarray
    columns: list[str]
    in_rotation: np.ndarray

    def row_of(self) -> dict[str, int]:
        return {str(key): i for i, key in enumerate(self.keys)}


def _rank_in_pool(values: pd.Series, pool: pd.Series) -> pd.Series:
    reference = np.sort(values[pool & values.notna()].to_numpy(dtype=float))
    out = pd.Series(np.nan, index=values.index)
    if reference.size < 10:
        return out
    valid = values.notna()
    numbers = values[valid].to_numpy(dtype=float)
    left = np.searchsorted(reference, numbers, side="left")
    right = np.searchsorted(reference, numbers, side="right")
    out.loc[valid] = (left + right) / (2.0 * reference.size)
    return out


def _rank_by_group(values: pd.Series, pool: pd.Series, groups: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=values.index)
    for _, index in values.groupby(groups).groups.items():
        out.loc[index] = _rank_in_pool(values.loc[index], pool.loc[index])
    return out


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce")


def _play_type_shares(frame: pd.DataFrame) -> pd.DataFrame:
    shares = pd.DataFrame({name: _numeric(frame, f"pt_freq_{name}") for name in PLAY_TYPES}, index=frame.index)
    tracked = shares.notna().any(axis=1)
    return shares.where(~tracked, shares.fillna(0.0)) / 100.0


def _table(keys: pd.Series, features: dict[str, pd.Series], caliber: pd.Series, in_rotation: pd.Series) -> StyleTable:
    frame = pd.DataFrame(features, index=keys.index).reindex(columns=FEATURE_COLUMNS)
    values = frame.to_numpy(dtype=float)
    return StyleTable(
        keys=keys.astype(str).to_numpy(),
        values=np.nan_to_num(values, nan=0.0),
        present=(~np.isnan(values)).astype(float),
        caliber=caliber.fillna(NEUTRAL_CALIBER).to_numpy(dtype=float),
        columns=list(FEATURE_COLUMNS),
        in_rotation=in_rotation.to_numpy(dtype=bool),
    )


def season_style_table(
    season_features: pd.DataFrame,
    pbp_features: pd.DataFrame,
    roles: dict[int, str],
    value_percentile: pd.Series,
) -> StyleTable:
    frame = build_advanced_frame(season_features, pbp_features, roles).reset_index(drop=True)
    seasons = frame["SEASON"].astype(str)
    rotation = _season_progress_mask(frame, _numeric(frame, "MIN").fillna(0.0))
    features: dict[str, pd.Series] = {}
    for name in BOX_FEATURES:
        features[f"box_{name}"] = _numeric(frame, f"{name}_pctile") / 100.0
    for name in SHOT_FEATURES:
        features[f"shot_{name}"] = _rank_by_group(_numeric(frame, name), rotation, seasons)
    for keys in ADVANCED_GROUPS.values():
        for key in keys:
            features[f"adv_{key}"] = _numeric(frame, f"adv_{key}_pct") / 100.0
    for name in TRACKING_FEATURES:
        features[f"trk_{name}"] = _rank_by_group(_numeric(frame, name), rotation, seasons)
    shares = _play_type_shares(frame)
    for name in PLAY_TYPES:
        features[f"pt_{name}"] = _rank_by_group(shares[name], rotation, seasons)
    keys = frame["PLAYER_ID"].astype(int).astype(str) + "|" + seasons
    return _table(keys, features, keys.map(value_percentile) / 100.0, rotation)


def _weighted_mean(frame: pd.DataFrame, values: pd.Series, weight: pd.Series) -> pd.Series:
    weight = weight.where(values.notna(), 0.0)
    total = weight.groupby(frame["PLAYER_ID"]).sum()
    return (values.fillna(0.0) * weight).groupby(frame["PLAYER_ID"]).sum() / total.where(total > 0)


def career_style_table(
    career: pd.DataFrame,
    season_features: pd.DataFrame,
    pbp_features: pd.DataFrame,
    roles: dict[int, str],
    value_percentile: pd.Series,
) -> StyleTable:
    seasons = build_advanced_frame(season_features, pbp_features, roles)
    seasons["PLAYER_ID"] = pd.to_numeric(seasons["PLAYER_ID"], errors="coerce").astype(int)
    minutes = _numeric(seasons, "MIN").fillna(0.0)
    ids = career["player_id"].astype(int).reset_index(drop=True)
    pool = pd.Series(True, index=ids.index)
    features: dict[str, pd.Series] = {}
    for name in BOX_FEATURES:
        features[f"box_{name}"] = _numeric(career.reset_index(drop=True), f"{name}_global_pctile") / 100.0
    for name in SHOT_FEATURES:
        weight = _numeric(seasons, SHOT_WEIGHT_COLUMN.get(name, "zone_fga")).fillna(0.0)
        features[f"shot_{name}"] = _rank_in_pool(ids.map(_weighted_mean(seasons, _numeric(seasons, name), weight)), pool)
    tracking_minutes = _numeric(seasons, "tracking_minutes").fillna(minutes)
    for name in TRACKING_FEATURES:
        features[f"trk_{name}"] = _rank_in_pool(ids.map(_weighted_mean(seasons, _numeric(seasons, name), tracking_minutes)), pool)
    shares = _play_type_shares(seasons)
    possessions = sum(_numeric(seasons, f"pt_poss_{name}").fillna(0.0) for name in PLAY_TYPES)
    for name in PLAY_TYPES:
        features[f"pt_{name}"] = _rank_in_pool(ids.map(_weighted_mean(seasons, shares[name], possessions)), pool)
    advanced = _career_frame(seasons)
    percentiles = advanced.pivot(index="PLAYER_ID", columns="metric", values="pct") if not advanced.empty else pd.DataFrame()
    for keys in ADVANCED_GROUPS.values():
        for key in keys:
            source = percentiles[key] if key in percentiles.columns else pd.Series(dtype=float)
            features[f"adv_{key}"] = ids.map(source) / 100.0
    keys = ids.astype(str)
    return _table(keys, features, keys.map(value_percentile) / 100.0, pool)


def style_distances(query: StyleTable, rows: np.ndarray, candidates: np.ndarray, weights: np.ndarray = FEATURE_WEIGHTS) -> np.ndarray:
    w2 = weights ** 2
    q_vals, q_present = query.values[rows], query.present[rows]
    c_vals, c_present = query.values[candidates], query.present[candidates]
    qw = q_present * w2
    numerator = (
        (c_present * c_vals ** 2) @ qw.T
        - 2.0 * (c_present * c_vals) @ (qw * q_vals).T
        + c_present @ (qw * q_vals ** 2).T
    )
    shared = c_present @ qw.T
    mean_square = np.maximum(numerator, 0.0) / np.maximum(shared, 1e-9)
    return np.sqrt(REFERENCE_SQUARED_WEIGHT * mean_square).T


def style_affinity(table: StyleTable, rows: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    playstyle = np.exp(-style_distances(table, rows, candidates) / PLAYSTYLE_BANDWIDTH)
    gap = table.caliber[rows][:, None] - table.caliber[candidates][None, :]
    return playstyle * np.exp(-(gap ** 2) / (2.0 * CALIBER_SIGMA ** 2))


def explain_match(table: StyleTable, i: int, j: int) -> str:
    index = {column: k for k, column in enumerate(table.columns)}
    gaps: list[tuple[str, float]] = []
    for label, columns in EXPLANATION_GROUPS.items():
        shared = [index[c] for c in columns if table.present[i, index[c]] and table.present[j, index[c]]]
        if shared:
            gaps.append((label, float(np.mean(np.abs(table.values[i, shared] - table.values[j, shared])))))
    labels = [label for label, _ in sorted(gaps, key=lambda item: item[1])[:3]]
    if not labels:
        return "Similar statistical profile."
    if len(labels) == 1:
        return f"Closest match in {labels[0]}."
    return "Closest match in " + ", ".join(labels[:-1]) + f", and {labels[-1]}."
