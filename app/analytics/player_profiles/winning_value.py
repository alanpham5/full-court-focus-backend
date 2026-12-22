from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

import json

from analytics.player_profiles.archetypes import height_bucket
from analytics.player_profiles.features import height_to_inches
from config import PLAYER_PBP_FEATURES_PATH, PLAYER_PROFILES_PATH

FREE_THROW_TRIP = 0.44

POSSESSION_CREDIT = {
    "AST": 0.75,
    "OREB": 0.5,
    "DREB": 0.25,
    "STL": 1.0,
    "BLK": 1.0,
    "PF": -0.5,
}

LEDGER_COMPONENTS = ("scoring", "playmaking", "ball_security", "rebounding", "defense", "impact")
VALUE_COMPONENTS = (*LEDGER_COMPONENTS, "role")

RIM_POINTS_PER_MISS = 2.0
DEFLECTION_CREDIT = 0.5
CHARGE_CREDIT = 1.0
SECONDARY_ASSIST_CREDIT = 0.25
ON_OFF_WEIGHT = 0.25
ON_OFF_PRIOR_MINUTES = 1500.0
POSSESSIONS_PER_36_PER_100 = 0.75
PBP_DETAILS = ("rim_protection", "deflections", "charges", "hockey_assists", "on_off")
PLAY_TYPES = (
    ("postup", "Post-ups"),
    ("isolation", "Isolation"),
    ("prballhandler", "Pick-and-roll ball handler"),
    ("prrollman", "Pick-and-roll roll man"),
    ("spotup", "Spot-ups"),
    ("transition", "Transition"),
    ("cut", "Cuts"),
    ("offscreen", "Off screens"),
    ("handoff", "Handoffs"),
    ("offrebound", "Putbacks"),
)
PLAY_TYPE_COLUMNS = tuple(f"pt_{kind}_{name}" for name, _ in PLAY_TYPES for kind in ("poss", "ppp"))
PLAY_TYPE_MIN_SHARE = 0.04
PLAY_TYPE_LIMIT = 6
SHOT_TYPES = ("rim", "midrange", "three", "free_throw")
SHOT_ZONES = ("restricted_area", "paint", "midrange", "left_corner3", "right_corner3", "above_break3")
ZONE_COLUMNS = tuple(f"zone_{zone}_{stat}" for zone in SHOT_ZONES for stat in ("fgm", "fga", "lg_pct", "lg_share"))
ZONE_STATS = ("made", "att", "xmade", "xatt")
PBP_COLUMNS = (
    "rim_fga",
    "rim_fgm",
    *ZONE_COLUMNS,
    "pt_total_poss",
    *PLAY_TYPE_COLUMNS,
    "rim_contests",
    "rim_dfg_saved",
    "deflections_per36",
    "hustle_minutes",
    "charges_per36",
    "secondary_ast_per36",
    "tracking_minutes",
    "on_off_net",
)

GAIN_SOURCES = ("scoring", "playmaking", "rebounding", "defense")
SKILL_PARTS = {
    "scoring": ("volume", "efficiency"),
    "playmaking": ("assists", "hockey_assists"),
    "rebounding": ("offensive", "defensive"),
    "defense": ("blocks", "steals", "fouls"),
}

ROTATION_MINUTES = 1000.0
FULL_SEASON_LEADER_MINUTES = 2000.0
PERCENTILE_PRIOR_MINUTES = 500.0
CAREER_POOL_MINUTES = 3000.0
USAGE_EFFICIENCY_RELIEF = 0.012
ROLE_PRIOR_MINUTES = 500.0
STARTER_MINUTES_PER_GAME = 32.0
BENCH_DISCOUNT_PER_MINUTE = 0.1
MINUTES_PER_GAME_CAP = 40.0
MAP_POOL_LIMIT = 320

BOX_COLUMNS = ("MIN", "PTS", "FGM", "FGA", "FTM", "FTA", "FG3M", "FG3A", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF")


def _numeric_box(frame: pd.DataFrame) -> pd.DataFrame:
    box = pd.DataFrame(index=frame.index)
    for column in BOX_COLUMNS:
        source = frame[column] if column in frame.columns else 0.0
        box[column] = pd.to_numeric(source, errors="coerce").fillna(0.0).astype(float)
    return box


def league_points_per_possession(frame: pd.DataFrame) -> pd.Series:
    box = _numeric_box(frame)
    box["SEASON"] = frame["SEASON"].astype(str)
    totals = box.groupby("SEASON")[["PTS", "FGA", "FTA", "TOV", "OREB"]].sum()
    possessions = totals.FGA + FREE_THROW_TRIP * totals.FTA + totals.TOV - totals.OREB
    return (totals.PTS / possessions.where(possessions > 0)).fillna(1.08)


def _per36(values: pd.Series, minutes: pd.Series) -> pd.Series:
    return (values / minutes.where(minutes > 0) * 36.0).fillna(0.0)


def _rotation_mask(seasons: pd.Series, minutes: pd.Series) -> pd.Series:
    season_progress = (minutes.groupby(seasons).transform("max") / FULL_SEASON_LEADER_MINUTES).clip(upper=1.0)
    return minutes >= ROTATION_MINUTES * season_progress


def _minutes_per_game(frame: pd.DataFrame, minutes: pd.Series) -> pd.Series:
    games = pd.to_numeric(frame["GP"], errors="coerce") if "GP" in frame.columns else pd.Series(np.nan, index=frame.index)
    return (minutes / games.where(games > 0)).fillna(0.0).clip(upper=MINUTES_PER_GAME_CAP)


def _expected_for_role(rates: pd.Series, minutes_per_game: pd.Series, minutes: pd.Series, seasons: pd.Series) -> pd.Series:
    expected = pd.Series(0.0, index=rates.index)
    for _, index in seasons.groupby(seasons).groups.items():
        weights = np.sqrt(minutes.loc[index].clip(lower=0.0).to_numpy())
        design = np.column_stack([np.ones(len(index)), minutes_per_game.loc[index].to_numpy()])
        coefficients, *_ = np.linalg.lstsq(design * weights[:, None], rates.loc[index].to_numpy() * weights, rcond=None)
        expected.loc[index] = design @ coefficients
    return expected


def role_adjusted_rate(raw: pd.Series, minutes_per_game: pd.Series, minutes: pd.Series, seasons: pd.Series) -> pd.Series:
    bench_discount = BENCH_DISCOUNT_PER_MINUTE * (STARTER_MINUTES_PER_GAME - minutes_per_game).clip(lower=0.0)
    discounted = raw - bench_discount
    expected = _expected_for_role(discounted, minutes_per_game, minutes, seasons)
    return (minutes * discounted + ROLE_PRIOR_MINUTES * expected) / (minutes + ROLE_PRIOR_MINUTES)


def _percentile_within(values: np.ndarray, pool: np.ndarray) -> np.ndarray:
    if pool.size == 0:
        return np.full(values.shape, 50.0)
    ordered = np.sort(pool)
    return 100.0 * np.searchsorted(ordered, values, side="right") / ordered.size


def _rotation_percentile(values: pd.Series, seasons: pd.Series, rotation: pd.Series) -> pd.Series:
    percentiles = pd.Series(50.0, index=values.index)
    for _, index in seasons.groupby(seasons).groups.items():
        pool = values.loc[index][rotation.loc[index]].to_numpy()
        percentiles.loc[index] = _percentile_within(values.loc[index].to_numpy(), pool)
    return percentiles


@lru_cache(maxsize=1)
def _stored_pbp_features() -> pd.DataFrame:
    if not PLAYER_PBP_FEATURES_PATH.exists():
        return pd.DataFrame(columns=["PLAYER_ID", "SEASON", *PBP_COLUMNS])
    pbp = pd.read_parquet(PLAYER_PBP_FEATURES_PATH)
    keep = ["PLAYER_ID", "SEASON", *[c for c in PBP_COLUMNS if c in pbp.columns]]
    return pbp[keep].drop_duplicates(["PLAYER_ID", "SEASON"])


def _attach_pbp(frame: pd.DataFrame, pbp: pd.DataFrame | None) -> pd.DataFrame:
    pbp = _stored_pbp_features() if pbp is None else pbp
    extra = pbp[["PLAYER_ID", "SEASON", *[c for c in PBP_COLUMNS if c in pbp.columns]]].copy()
    extra["PLAYER_ID"] = pd.to_numeric(extra["PLAYER_ID"], errors="coerce")
    extra["SEASON"] = extra["SEASON"].astype(str)
    left = frame.drop(columns=[c for c in PBP_COLUMNS if c in frame.columns])
    left["_pid"] = pd.to_numeric(left["PLAYER_ID"], errors="coerce")
    left["SEASON"] = left["SEASON"].astype(str)
    merged = left.merge(extra.rename(columns={"PLAYER_ID": "_pid"}), on=["_pid", "SEASON"], how="left")
    merged.index = frame.index
    for column in PBP_COLUMNS:
        if column not in merged.columns:
            merged[column] = np.nan
    return merged.drop(columns="_pid")


def _season_centered(values: pd.Series, seasons: pd.Series, rotation: pd.Series) -> pd.Series:
    mean = values.where(rotation).groupby(seasons).transform("mean")
    return (values - mean).fillna(0.0)


def _pbp_terms(frame: pd.DataFrame, box: pd.DataFrame, ppp: pd.Series, seasons: pd.Series, rotation: pd.Series) -> dict[str, pd.Series]:
    minutes = box.MIN
    steals36 = _per36(box.STL, minutes)
    rim_saved = _per36(RIM_POINTS_PER_MISS * frame["rim_contests"] * frame["rim_dfg_saved"] / 100.0, minutes).where(frame["rim_contests"].notna())
    extra_deflections = (frame["deflections_per36"] - steals36).clip(lower=0.0)
    shrunk_on_off = (
        (minutes * frame["on_off_net"] + ON_OFF_PRIOR_MINUTES * frame["on_off_net"].where(rotation).groupby(seasons).transform("mean"))
        / (minutes + ON_OFF_PRIOR_MINUTES)
    )
    return {
        "rim_protection": _season_centered(rim_saved, seasons, rotation),
        "deflections": _season_centered(ppp * DEFLECTION_CREDIT * extra_deflections, seasons, rotation),
        "charges": _season_centered(ppp * CHARGE_CREDIT * frame["charges_per36"], seasons, rotation),
        "hockey_assists": _season_centered(ppp * SECONDARY_ASSIST_CREDIT * frame["secondary_ast_per36"], seasons, rotation),
        "on_off": _season_centered(ON_OFF_WEIGHT * POSSESSIONS_PER_36_PER_100 * shrunk_on_off, seasons, rotation),
    }


def _shot_type_columns(frame: pd.DataFrame, box: pd.DataFrame, break_even: pd.Series) -> None:
    minutes = box.MIN
    has_zones = frame["rim_fga"].notna() & frame["rim_fgm"].notna()
    rim_made = frame["rim_fgm"].where(has_zones, 0.0).astype(float)
    rim_attempts = frame["rim_fga"].where(has_zones, 0.0).astype(float)
    twos_made = (box.FGM - box.FG3M).clip(lower=0.0)
    twos_attempts = (box.FGA - box.FG3A).clip(lower=0.0)
    rim_made = rim_made.clip(upper=twos_made)
    rim_attempts = rim_attempts.clip(upper=twos_attempts)
    shots = {
        "rim": (2.0 * rim_made, rim_made, rim_attempts, rim_attempts),
        "midrange": (2.0 * (twos_made - rim_made), twos_made - rim_made, twos_attempts - rim_attempts, twos_attempts - rim_attempts),
        "three": (3.0 * box.FG3M, box.FG3M, box.FG3A, box.FG3A),
        "free_throw": (box.FTM, box.FTM, box.FTA, FREE_THROW_TRIP * box.FTA),
    }
    for name, (points, made, attempts, possessions) in shots.items():
        frame[f"pva_shot_{name}"] = _per36(points - break_even * possessions, minutes)
        frame[f"shot_{name}_made36"] = _per36(made, minutes)
        frame[f"shot_{name}_att36"] = _per36(attempts, minutes)
    frame["shot_has_zones"] = has_zones
    _zone_columns(frame, box)


def _zone_columns(frame: pd.DataFrame, box: pd.DataFrame) -> None:
    minutes = box.MIN
    zone_attempts = sum(frame[f"zone_{zone}_fga"] for zone in SHOT_ZONES)
    zoned = zone_attempts.notna()
    for zone in SHOT_ZONES:
        made, attempts = frame[f"zone_{zone}_fgm"], frame[f"zone_{zone}_fga"]
        frame[f"zone_{zone}_made"] = _per36(made, minutes).where(zoned)
        frame[f"zone_{zone}_att"] = _per36(attempts, minutes).where(zoned)
        frame[f"zone_{zone}_xmade"] = _per36(attempts * frame[f"zone_{zone}_lg_pct"], minutes).where(zoned)
        frame[f"zone_{zone}_xatt"] = _per36(zone_attempts * frame[f"zone_{zone}_lg_share"], minutes).where(zoned)
    season_totals = pd.DataFrame({"FTM": box.FTM, "FTA": box.FTA, "FGA": box.FGA, "SEASON": frame["SEASON"]}).groupby("SEASON").sum()
    league_ft_pct = frame["SEASON"].map(season_totals["FTM"] / season_totals["FTA"].where(season_totals["FTA"] > 0))
    league_ft_rate = frame["SEASON"].map(season_totals["FTA"] / season_totals["FGA"].where(season_totals["FGA"] > 0))
    frame["zone_free_throw_made"] = _per36(box.FTM, minutes)
    frame["zone_free_throw_att"] = _per36(box.FTA, minutes)
    frame["zone_free_throw_xmade"] = _per36(box.FTA * league_ft_pct, minutes)
    frame["zone_free_throw_xatt"] = _per36(box.FGA * league_ft_rate, minutes)
    frame["zone_field_goal_att"] = _per36(box.FGA, minutes)


def _zone_value_columns() -> list[str]:
    return [f"zone_{zone}_{stat}" for zone in (*SHOT_ZONES, "free_throw") for stat in ZONE_STATS] + ["zone_field_goal_att"]


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(float(numerator / denominator), 4) if denominator and denominator > 0 and pd.notna(numerator) else None


def _zone_entries(row: pd.Series) -> list[dict[str, Any]]:
    total = sum(float(row[f"zone_{zone}_att"]) for zone in SHOT_ZONES if pd.notna(row[f"zone_{zone}_att"]))
    if total <= 0:
        return []
    entries = []
    for zone in SHOT_ZONES:
        made, attempts = float(row[f"zone_{zone}_made"]), float(row[f"zone_{zone}_att"])
        entries.append(
            {
                "key": zone,
                "made": round(made, 2),
                "attempts": round(attempts, 2),
                "pct": _ratio(made, attempts),
                "league_pct": _ratio(float(row[f"zone_{zone}_xmade"]), attempts) if attempts > 0 else None,
                "share": _ratio(attempts, total),
                "league_share": _ratio(float(row[f"zone_{zone}_xatt"]), total),
            }
        )
    made, attempts = float(row["zone_free_throw_made"]), float(row["zone_free_throw_att"])
    field_goals = float(row["zone_field_goal_att"])
    entries.append(
        {
            "key": "free_throw",
            "made": round(made, 2),
            "attempts": round(attempts, 2),
            "pct": _ratio(made, attempts),
            "league_pct": _ratio(float(row["zone_free_throw_xmade"]), attempts) if attempts > 0 else None,
            "share": _ratio(attempts, field_goals),
            "league_share": _ratio(float(row["zone_free_throw_xatt"]), field_goals),
        }
    )
    return entries


def _league_play_type_ppp(frame: pd.DataFrame) -> None:
    for name, _ in PLAY_TYPES:
        possessions = frame[f"pt_poss_{name}"].fillna(0.0)
        points = possessions * frame[f"pt_ppp_{name}"].fillna(0.0)
        totals = pd.DataFrame({"points": points, "poss": possessions, "SEASON": frame["SEASON"]}).groupby("SEASON").sum()
        frame[f"pt_league_{name}"] = frame["SEASON"].map(totals["points"] / totals["poss"].where(totals["poss"] > 0))


def _part_column(skill: str, part: str, kind: str = "pva_part") -> str:
    return f"{kind}_{skill}_{part}"


def _skill_part_columns(frame: pd.DataFrame, box: pd.DataFrame, ppp: pd.Series, break_even: pd.Series, usage: pd.Series, rotation_usage: pd.Series, terms: dict[str, pd.Series]) -> None:
    minutes = box.MIN
    seasons = frame["SEASON"]
    shot_possessions = box.FGA + FREE_THROW_TRIP * box.FTA
    true_shooting = (box.PTS / (2.0 * shot_possessions.where(shot_possessions > 0)))
    season_totals = pd.DataFrame({"PTS": box.PTS, "shots": shot_possessions, "SEASON": seasons}).groupby("SEASON").sum()
    league_true_shooting = seasons.map(season_totals["PTS"] / (2.0 * season_totals["shots"].where(season_totals["shots"] > 0)))
    parts = {
        ("scoring", "volume"): (_per36((ppp - break_even) * shot_possessions, minutes), usage, rotation_usage),
        ("scoring", "efficiency"): (_per36(box.PTS - ppp * shot_possessions, minutes), true_shooting, league_true_shooting),
        ("playmaking", "assists"): (_per36(ppp * POSSESSION_CREDIT["AST"] * box.AST, minutes), _per36(box.AST, minutes), None),
        ("playmaking", "hockey_assists"): (terms["hockey_assists"], frame["secondary_ast_per36"], None),
        ("rebounding", "offensive"): (_per36(ppp * POSSESSION_CREDIT["OREB"] * box.OREB, minutes), _per36(box.OREB, minutes), None),
        ("rebounding", "defensive"): (_per36(ppp * POSSESSION_CREDIT["DREB"] * box.DREB, minutes), _per36(box.DREB, minutes), None),
        ("defense", "blocks"): (_per36(ppp * POSSESSION_CREDIT["BLK"] * box.BLK, minutes) + terms["rim_protection"], _per36(box.BLK, minutes), None),
        ("defense", "steals"): (_per36(ppp * POSSESSION_CREDIT["STL"] * box.STL, minutes) + terms["deflections"] + terms["charges"], _per36(box.STL, minutes), None),
        ("defense", "fouls"): (_per36(ppp * POSSESSION_CREDIT["PF"] * box.PF, minutes), _per36(box.PF, minutes), None),
    }
    for (skill, part), (value, rate, league) in parts.items():
        frame[_part_column(skill, part)] = value
        frame[_part_column(skill, part, "part_rate")] = rate
        frame[_part_column(skill, part, "part_league")] = league if league is not None else np.nan


RANKED_COMPONENTS = ("scoring", "playmaking", "rebounding", "defense", "ball_security", "impact")
RANK_SCOPES = ("league", "height")


def _rank_targets() -> dict[str, str]:
    targets = {"total": "pva_per36"}
    targets.update({name: f"pva_{name}" for name in RANKED_COMPONENTS})
    targets.update({f"{skill}.{part}": _part_column(skill, part) for skill, parts in SKILL_PARTS.items() for part in parts})
    return targets


def _height_group(height: Any) -> str | None:
    return height_bucket(height) if height_to_inches(height) > 0 else None


@lru_cache(maxsize=1)
def _profile_heights() -> dict[str, str]:
    if not PLAYER_PROFILES_PATH.exists():
        return {}
    with PLAYER_PROFILES_PATH.open() as handle:
        profiles = json.load(handle)
    return {str(pid): profile.get("height") for pid, profile in profiles.items() if profile.get("height")}


def _player_height_groups(frame: pd.DataFrame) -> pd.Series:
    known = frame.dropna(subset=["HEIGHT"]) if "HEIGHT" in frame.columns else frame.iloc[0:0]
    latest = known.groupby("player_id")["HEIGHT"].last()
    heights = {**_profile_heights(), **latest.to_dict()}
    return pd.Series({pid: _height_group(height) for pid, height in heights.items()}, dtype=object)


def _ranks_within(values: pd.Series, minutes: pd.Series, groups: pd.Series, in_pool: pd.Series, prior_minutes: float) -> pd.Series:
    ranks = pd.Series(np.nan, index=values.index)
    for _, index in groups.dropna().groupby(groups.dropna()).groups.items():
        group_values = values.loc[index]
        pool_mask = in_pool.loc[index]
        if not pool_mask.any():
            continue
        mean = float(group_values[pool_mask].mean())
        weight = minutes.loc[index]
        stable = (weight * group_values + prior_minutes * mean) / (weight + prior_minutes)
        ranks.loc[index] = _percentile_within(stable.to_numpy(), stable[pool_mask].to_numpy())
    return ranks


def _rank_columns(frame: pd.DataFrame, minutes: pd.Series, scopes: dict[str, pd.Series], in_pool: pd.Series) -> pd.DataFrame:
    columns = {}
    for scope, groups in scopes.items():
        for key, column in _rank_targets().items():
            prior = 0.0 if key == "total" else PERCENTILE_PRIOR_MINUTES
            columns[f"rank|{scope}|{key}"] = _ranks_within(frame[column].astype(float), minutes, groups, in_pool, prior)
    return pd.DataFrame(columns, index=frame.index)


def _measured(row: pd.Series, key: str) -> bool:
    if "." not in key:
        return True
    skill, part = key.split(".")
    return not pd.isna(row[_part_column(skill, part, "part_rate")])


def _rank_payload(row: pd.Series) -> dict[str, dict[str, int]]:
    return {
        scope: {
            key: int(round(float(row[f"rank|{scope}|{key}"])))
            for key in _rank_targets()
            if not pd.isna(row[f"rank|{scope}|{key}"]) and _measured(row, key)
        }
        for scope in RANK_SCOPES
    }


def _part_value_columns() -> list[str]:
    return [_part_column(skill, part) for skill, parts in SKILL_PARTS.items() for part in parts]


def _part_rate_columns() -> list[str]:
    return [_part_column(skill, part, kind) for skill, parts in SKILL_PARTS.items() for part in parts for kind in ("part_rate", "part_league")]


def _optional(value: Any, digits: int) -> float | None:
    return None if value is None or pd.isna(value) else round(float(value), digits)


def _breakdown(row: pd.Series) -> dict[str, list[dict[str, Any]]]:
    return {
        skill: [
            {
                "key": part,
                "value": round(float(row[_part_column(skill, part)]), 2),
                "rate": _optional(row[_part_column(skill, part, "part_rate")], 3),
                "league": _optional(row[_part_column(skill, part, "part_league")], 3),
            }
            for part in parts
        ]
        for skill, parts in SKILL_PARTS.items()
    }


def add_winning_value_columns(season_features: pd.DataFrame, pbp_features: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = _attach_pbp(season_features.copy(), pbp_features)
    frame["SEASON"] = frame["SEASON"].astype(str)
    box = _numeric_box(frame)
    minutes = box.MIN
    ppp = frame["SEASON"].map(league_points_per_possession(frame)).astype(float)
    frame["league_ppp"] = ppp

    seasons = frame["SEASON"]
    shot_possessions = box.FGA + FREE_THROW_TRIP * box.FTA
    usage = _per36(shot_possessions + box.TOV, minutes)
    rotation = _rotation_mask(seasons, minutes)
    rotation_usage = seasons.map(usage[rotation].groupby(seasons[rotation]).mean()).fillna(usage.mean())
    break_even_efficiency = ppp - USAGE_EFFICIENCY_RELIEF * (usage - rotation_usage)
    components = {
        "scoring": box.PTS - break_even_efficiency * shot_possessions,
        "playmaking": ppp * POSSESSION_CREDIT["AST"] * box.AST,
        "ball_security": -ppp * box.TOV,
        "rebounding": ppp * (POSSESSION_CREDIT["OREB"] * box.OREB + POSSESSION_CREDIT["DREB"] * box.DREB),
        "defense": ppp * (POSSESSION_CREDIT["STL"] * box.STL + POSSESSION_CREDIT["BLK"] * box.BLK + POSSESSION_CREDIT["PF"] * box.PF),
    }
    for name, totals in components.items():
        frame[f"pva_{name}"] = _per36(totals, minutes)
    _shot_type_columns(frame, box, break_even_efficiency)
    _league_play_type_ppp(frame)
    terms = _pbp_terms(frame, box, ppp, seasons, rotation)
    for name, values in terms.items():
        frame[f"pva_pbp_{name}"] = values
    _skill_part_columns(frame, box, ppp, break_even_efficiency, usage, rotation_usage, terms)
    frame["pva_playmaking"] += terms["hockey_assists"]
    frame["pva_defense"] += terms["rim_protection"] + terms["deflections"] + terms["charges"]
    frame["pva_impact"] = terms["on_off"]
    frame["pva_has_tracking"] = frame["rim_contests"].notna() | frame["deflections_per36"].notna()
    raw = sum(frame[f"pva_{name}"] for name in LEDGER_COMPONENTS)
    minutes_per_game = _minutes_per_game(frame, minutes)
    frame["pva_raw_per36"] = raw
    frame["pva_minutes_per_game"] = minutes_per_game
    frame["pva_role"] = role_adjusted_rate(raw, minutes_per_game, minutes, seasons) - raw
    frame["pva_per36"] = raw + frame["pva_role"]

    frame["pva_percentile"] = _rotation_percentile(frame["pva_per36"], seasons, rotation)
    raw_prior = seasons.map(raw[rotation].groupby(seasons[rotation]).mean()).fillna(raw.mean())
    raw_stabilized = (minutes * raw + PERCENTILE_PRIOR_MINUTES * raw_prior) / (minutes + PERCENTILE_PRIOR_MINUTES)
    frame["pva_ledger_percentile"] = _rotation_percentile(raw_stabilized, seasons, rotation)

    frame["pva_total"] = frame["pva_per36"] * minutes / 36.0
    for name in GAIN_SOURCES:
        values = frame[f"pva_{name}"]
        prior = seasons.map(values[rotation].groupby(seasons[rotation]).mean()).fillna(values.mean())
        stable = (minutes * values + PERCENTILE_PRIOR_MINUTES * prior) / (minutes + PERCENTILE_PRIOR_MINUTES)
        frame[f"pva_{name}_pct"] = 50.0
        for season, index in frame.groupby("SEASON").groups.items():
            pool = stable.loc[index][rotation.loc[index]].to_numpy()
            frame.loc[index, f"pva_{name}_pct"] = _percentile_within(stable.loc[index].to_numpy(), pool)
    frame["in_rotation"] = rotation
    return frame


def with_value_percentile(season_features: pd.DataFrame | None) -> pd.DataFrame | None:
    if season_features is None or season_features.empty or "SEASON" not in season_features.columns:
        return season_features
    values = add_winning_value_columns(season_features)
    enriched = season_features.copy()
    enriched["pva_percentile"] = values["pva_ledger_percentile"].to_numpy()
    enriched["pva_per36"] = values["pva_raw_per36"].to_numpy()
    return enriched


SOURCE_NAMES = {"scoring": "scoring", "playmaking": "playmaking", "rebounding": "rebounding", "defense": "defense"}


def _signed(value: float) -> str:
    return f"{value:+.1f}"


def source_label(gains: dict[str, float]) -> str:
    ranked = sorted(((float(gains[name]), name) for name in GAIN_SOURCES if float(gains[name]) > 0.05), reverse=True)
    if not ranked:
        return "No skill adds points above average yet"
    parts = [f"{_signed(value)} from {SOURCE_NAMES[name]}" for value, name in ranked[:2]]
    return ", ".join(parts)


def _shot_entries(row: pd.Series, has_zones: bool) -> list[dict[str, Any]]:
    entries = []
    for name in SHOT_TYPES:
        if name == "rim" and not has_zones:
            continue
        entries.append(
            {
                "key": name if has_zones or name != "midrange" else "twos",
                "points": round(float(row[f"pva_shot_{name}"]), 2),
                "made": round(float(row[f"shot_{name}_made36"]), 2),
                "attempts": round(float(row[f"shot_{name}_att36"]), 2),
            }
        )
    return entries


def _play_type_entries(possessions: dict[str, float], ppp: dict[str, float], league: dict[str, float], minutes: float) -> list[dict[str, Any]]:
    total = sum(possessions.values())
    if total <= 0 or minutes <= 0:
        return []
    labels = dict(PLAY_TYPES)
    entries = []
    for name, poss in sorted(possessions.items(), key=lambda item: item[1], reverse=True):
        share = poss / total
        if share < PLAY_TYPE_MIN_SHARE or pd.isna(ppp.get(name)) or pd.isna(league.get(name)):
            continue
        entries.append(
            {
                "key": name,
                "label": labels[name],
                "share": round(float(share), 3),
                "per36": round(float(poss / minutes * 36.0), 2),
                "ppp": round(float(ppp[name]), 3),
                "league_ppp": round(float(league[name]), 3),
            }
        )
    return entries[:PLAY_TYPE_LIMIT]


def _season_play_types(row: pd.Series) -> list[dict[str, Any]]:
    possessions = {name: float(row[f"pt_poss_{name}"]) for name, _ in PLAY_TYPES if pd.notna(row[f"pt_poss_{name}"])}
    ppp = {name: row[f"pt_ppp_{name}"] for name, _ in PLAY_TYPES}
    league = {name: row[f"pt_league_{name}"] for name, _ in PLAY_TYPES}
    return _play_type_entries(possessions, ppp, league, float(row["MIN"] or 0.0))


def _possession_value_payload(
    per36: float,
    percentile: float,
    total: float,
    components: dict[str, float],
    details: dict[str, float],
    tracked: bool,
    shots: list[dict[str, Any]],
    zones: list[dict[str, Any]],
    play_types: list[dict[str, Any]],
    skill_ranks: dict[str, float],
    raw_per36: float,
    minutes_per_game: float,
    breakdown: dict[str, list[dict[str, Any]]],
    ranks: dict[str, dict[str, int]],
    height_group: str | None,
    height_pool: int,
) -> dict[str, Any]:
    return {
        "per36": round(float(per36), 2),
        "raw_per36": round(float(raw_per36), 2),
        "minutes_per_game": round(float(minutes_per_game), 1),
        "percentile": round(float(percentile), 1),
        "total": round(float(total), 1),
        "components": {name: round(float(components[name]), 2) for name in VALUE_COMPONENTS},
        "details": {name: round(float(details[name]), 2) for name in PBP_DETAILS},
        "tracked": bool(tracked),
        "shots": shots,
        "zones": zones,
        "play_types": play_types,
        "label": source_label(components),
        "skill_ranks": {name: round(float(skill_ranks[name]), 1) for name in GAIN_SOURCES},
        "breakdown": breakdown,
        "ranks": ranks,
        "height_group": height_group,
        "height_pool": int(height_pool),
    }


def _season_entry(row: pd.Series, height_pool: int) -> dict[str, Any]:
    return {
        "possession_value": _possession_value_payload(
            row["pva_per36"],
            row["pva_percentile"],
            row["pva_total"],
            {name: row[f"pva_{name}"] for name in VALUE_COMPONENTS},
            {name: row[f"pva_pbp_{name}"] for name in PBP_DETAILS},
            row["pva_has_tracking"],
            _shot_entries(row, bool(row["shot_has_zones"])),
            _zone_entries(row),
            _season_play_types(row),
            {name: row[f"pva_{name}_pct"] for name in GAIN_SOURCES},
            row["pva_raw_per36"],
            row["pva_minutes_per_game"],
            _breakdown(row),
            _rank_payload(row),
            row["height_group"],
            height_pool,
        ),
    }


def _timeline_point(row: pd.Series) -> dict[str, Any]:
    return {
        "season": str(row["SEASON"]),
        "team": str(row.get("TEAM_ABBREVIATION", "") or ""),
        "minutes": int(float(row["MIN"] or 0.0)),
        "pva_per36": round(float(row["pva_per36"]), 2),
        "pva_percentile": round(float(row["pva_percentile"]), 1),
        "pva_total": round(float(row["pva_total"]), 1),
    }


def _map_points(pool: pd.DataFrame, names: pd.Series) -> list[dict[str, Any]]:
    pool = pool.sort_values("minutes", ascending=False).head(MAP_POOL_LIMIT)
    return [
        {
            "id": int(pid),
            "name": str(names.get(pid, "")),
            "group": row.get("height_group"),
            "value": round(float(row["pva_per36"]), 2),
            **{name: round(float(row[f"pva_{name}"]), 2) for name in GAIN_SOURCES},
        }
        for pid, row in pool.iterrows()
    ]


def _career_play_types(frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    minutes = frame.groupby("player_id")["MIN"].sum()
    sums: dict[str, pd.DataFrame] = {}
    for name, _ in PLAY_TYPES:
        poss = frame[f"pt_poss_{name}"].fillna(0.0)
        parts = pd.DataFrame(
            {
                "player_id": frame["player_id"],
                "poss": poss,
                "points": poss * frame[f"pt_ppp_{name}"].fillna(0.0),
                "league": poss * frame[f"pt_league_{name}"].fillna(0.0),
            }
        )
        sums[name] = parts.groupby("player_id").sum()
    out: dict[str, list[dict[str, Any]]] = {}
    for pid in minutes.index:
        possessions = {name: float(sums[name].at[pid, "poss"]) for name, _ in PLAY_TYPES if sums[name].at[pid, "poss"] > 0}
        if not possessions:
            out[pid] = []
            continue
        ppp = {name: sums[name].at[pid, "points"] / possessions[name] for name in possessions}
        league = {name: sums[name].at[pid, "league"] / possessions[name] for name in possessions}
        played = frame.loc[(frame["player_id"] == pid) & frame["pt_total_poss"].notna(), "MIN"].sum()
        out[pid] = _play_type_entries(possessions, ppp, league, float(played))
    return out


def _career_rates(frame: pd.DataFrame, minutes: pd.Series) -> pd.DataFrame:
    rates = frame[_part_rate_columns()].astype(float)
    numerator = rates.fillna(0.0).mul(minutes, axis=0).groupby(frame["player_id"]).sum()
    denominator = rates.notna().mul(minutes, axis=0).groupby(frame["player_id"]).sum()
    return numerator / denominator.where(denominator > 0)


def _career_entries(frame: pd.DataFrame, height_groups: pd.Series) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    shot_columns = [f"{prefix}{name}{suffix}" for name in SHOT_TYPES for prefix, suffix in (("pva_shot_", ""), ("shot_", "_made36"), ("shot_", "_att36"))]
    weighted_columns = ["pva_per36", "pva_raw_per36", *_part_value_columns(), *[f"pva_{name}" for name in VALUE_COMPONENTS], *[f"pva_pbp_{name}" for name in PBP_DETAILS], *shot_columns, *_zone_value_columns()]
    tracked = frame.groupby("player_id")["pva_has_tracking"].any()
    zoned = frame.groupby("player_id")["shot_has_zones"].all()
    minutes = frame["MIN"].astype(float).clip(lower=0.0)
    weighted = frame[weighted_columns].mul(minutes, axis=0)
    weighted["player_id"] = frame["player_id"]
    weighted["MIN"] = minutes
    sums = weighted.groupby("player_id").sum()
    total_minutes = sums.pop("MIN")
    games = pd.to_numeric(frame["GP"], errors="coerce").fillna(0.0) if "GP" in frame.columns else pd.Series(0.0, index=frame.index)
    total_games = games.groupby(frame["player_id"]).sum()
    careers = sums.div(total_minutes.where(total_minutes > 0), axis=0).fillna(0.0)
    careers = careers.join(_career_rates(frame, minutes))
    names = frame.groupby("player_id")["PLAYER_NAME"].last() if "PLAYER_NAME" in frame.columns else pd.Series(dtype=str)

    in_pool = total_minutes >= CAREER_POOL_MINUTES
    careers["height_group"] = careers.index.map(height_groups)
    league_scope = pd.Series("all", index=careers.index)
    careers = careers.join(_rank_columns(careers, total_minutes, {"league": league_scope, "height": careers["height_group"]}, in_pool))
    career_pool_sizes = careers.loc[in_pool, "height_group"].value_counts()
    pool = careers.loc[in_pool, "pva_per36"].to_numpy()
    pool_mean = float(pool.mean()) if pool.size else 0.0
    stabilized = (total_minutes * careers["pva_per36"] + PERCENTILE_PRIOR_MINUTES * pool_mean) / (total_minutes + PERCENTILE_PRIOR_MINUTES)
    percentiles = _percentile_within(stabilized.to_numpy(), stabilized[in_pool].to_numpy())
    careers["minutes"] = total_minutes
    play_types = _career_play_types(frame)
    skill_ranks: dict[str, np.ndarray] = {}
    for name in GAIN_SOURCES:
        values = careers[f"pva_{name}"]
        mean = float(values[in_pool].mean()) if in_pool.any() else 0.0
        stable = (total_minutes * values + PERCENTILE_PRIOR_MINUTES * mean) / (total_minutes + PERCENTILE_PRIOR_MINUTES)
        skill_ranks[name] = _percentile_within(stable.to_numpy(), stable[in_pool].to_numpy())

    entries: dict[str, dict[str, Any]] = {}
    for position, ((pid, row), percentile) in enumerate(zip(careers.iterrows(), percentiles)):
        entries[pid] = {
            "possession_value": _possession_value_payload(
                row["pva_per36"],
                percentile,
                row["pva_per36"] * row["minutes"] / 36.0,
                {name: row[f"pva_{name}"] for name in VALUE_COMPONENTS},
                {name: row[f"pva_pbp_{name}"] for name in PBP_DETAILS},
                tracked.get(pid, False),
                _shot_entries(row, bool(zoned.get(pid, False))),
                _zone_entries(row),
                play_types.get(pid, []),
                {name: skill_ranks[name][position] for name in GAIN_SOURCES},
                row["pva_raw_per36"],
                row["minutes"] / total_games[pid] if total_games.get(pid, 0) > 0 else 0.0,
                _breakdown(row),
                _rank_payload(row),
                row["height_group"],
                int(career_pool_sizes.get(row["height_group"], 0)),
            ),
        }
    return entries, _map_points(careers[in_pool], names)


def build_winning_value_index(season_features: pd.DataFrame) -> dict[str, dict]:
    empty = {"seasons": {}, "careers": {}, "timelines": {}}
    if season_features is None or season_features.empty or "SEASON" not in season_features.columns:
        return empty
    frame = add_winning_value_columns(season_features)
    frame["player_id"] = pd.to_numeric(frame["PLAYER_ID"], errors="coerce").fillna(0).astype(int).astype(str)
    frame = frame.sort_values(["player_id", "SEASON"])
    height_groups = _player_height_groups(frame)
    frame["height_group"] = frame["player_id"].map(height_groups)
    season_groups = frame["SEASON"].astype(str)
    height_scope = (season_groups + "|" + frame["height_group"]).where(frame["height_group"].notna())
    minutes = frame["MIN"].astype(float).clip(lower=0.0)
    frame = frame.join(_rank_columns(frame, minutes, {"league": season_groups, "height": height_scope}, frame["in_rotation"]))
    pool_sizes = height_scope[frame["in_rotation"]].value_counts()

    seasons: dict[str, dict[str, Any]] = {}
    timelines: dict[str, list[dict[str, Any]]] = {}
    for position, (_, row) in enumerate(frame.iterrows()):
        entry = _season_entry(row, int(pool_sizes.get(height_scope.iloc[position], 0)))
        seasons[f"{row['player_id']}|{row['SEASON']}"] = entry
        timelines.setdefault(row["player_id"], []).append(_timeline_point(row))

    names = frame.set_index("player_id")["PLAYER_NAME"] if "PLAYER_NAME" in frame.columns else pd.Series(dtype=str)
    names = names[~names.index.duplicated(keep="last")]
    maps: dict[str, list[dict[str, Any]]] = {}
    for season, group in frame[frame["in_rotation"]].groupby("SEASON"):
        pool = group.set_index("player_id").assign(minutes=group["MIN"].to_numpy())
        maps[season] = _map_points(pool, names)

    careers, career_map = _career_entries(frame, height_groups)
    maps["career"] = career_map
    return {"seasons": seasons, "careers": careers, "timelines": timelines, "maps": maps}


def value_leaders(index: dict[str, dict], season: str | None, limit: int) -> list[dict[str, Any]]:
    seasons = sorted(key for key in index["maps"] if key != "career")
    chosen = season if season in index["maps"] else (seasons[-1] if seasons else "career")
    def entry_for(point: dict[str, Any]) -> dict[str, Any] | None:
        return index["seasons"].get(f"{point['id']}|{chosen}") if chosen != "career" else index["careers"].get(str(point["id"]))

    candidates = [(point, entry_for(point)) for point in index["maps"].get(chosen, [])]
    candidates = [(point, entry) for point, entry in candidates if entry]
    ranked = sorted(candidates, key=lambda pair: pair[1]["possession_value"]["per36"], reverse=True)[:limit]
    leaders = []
    for point, entry in ranked:
        leaders.append(
            {
                "player_id": point["id"],
                "player_name": point["name"],
                "season": chosen,
                "per36": entry["possession_value"]["per36"],
                "percentile": entry["possession_value"]["percentile"],
                "total": entry["possession_value"]["total"],
                "label": entry["possession_value"]["label"],
            }
        )
    return leaders


def winning_value_fields(index: dict[str, dict], player_id: int | str, season: str | None = None) -> dict[str, Any]:
    pid = str(player_id)
    entry = index["seasons"].get(f"{pid}|{season}") if season else index["careers"].get(pid)
    if entry is None:
        return {}
    return {**entry, "value_map": index["maps"].get(season or "career", []), "impact_timeline": index["timelines"].get(pid, [])}
