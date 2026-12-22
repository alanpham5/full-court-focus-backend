from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analytics.player_profiles.advanced_metrics import SPECS, advanced_profile_fields
from analytics.player_profiles.player_badges import player_badges
from analytics.player_profiles.winning_value import FREE_THROW_TRIP, GAIN_SOURCES, winning_value_fields

SEASON_QUALIFYING_MINUTES = 300.0
CAREER_QUALIFYING_MINUTES = 1000.0
FULL_SEASON_LEADER_MINUTES = 2000.0
TOTAL_COLUMNS = ("GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA")
BOX_KEYS = ("pts", "reb", "ast", "stl", "blk", "tov", "fg_pct", "fg3_pct", "ft_pct", "ts_pct")
VALUE_SORTS = ("value", "value_total", "value_raw", "gp", "mpg")
BADGES_SHOWN = 3


def advanced_columns() -> list[dict[str, Any]]:
    return [
        {"key": spec.key, "label": spec.label, "category": spec.category, "unit": spec.unit, "direction": spec.direction, "definition": spec.definition}
        for spec in SPECS
    ]


def sortable_keys() -> set[str]:
    return {
        *VALUE_SORTS,
        *(f"skill_{name}" for name in GAIN_SOURCES),
        *(f"box_{key}" for key in BOX_KEYS),
        *(f"adv_{spec.key}" for spec in SPECS),
    }


def _totals(frame: pd.DataFrame) -> pd.DataFrame:
    totals = pd.DataFrame(index=frame.index)
    for column in TOTAL_COLUMNS:
        source = frame[column] if column in frame.columns else 0.0
        totals[column] = pd.to_numeric(source, errors="coerce").fillna(0.0).astype(float)
    totals["PLAYER_ID"] = pd.to_numeric(frame["PLAYER_ID"], errors="coerce").fillna(0).astype(int)
    totals["PLAYER_NAME"] = frame["PLAYER_NAME"].astype(str) if "PLAYER_NAME" in frame.columns else ""
    totals["TEAM"] = frame["TEAM_ABBREVIATION"].astype(str) if "TEAM_ABBREVIATION" in frame.columns else ""
    totals["SEASON"] = frame["SEASON"].astype(str)
    return totals


def _career_totals(frame: pd.DataFrame) -> pd.DataFrame:
    totals = _totals(frame).sort_values("SEASON")
    summed = totals.groupby("PLAYER_ID")[list(TOTAL_COLUMNS)].sum()
    grouped = totals.groupby("PLAYER_ID")
    summed["PLAYER_NAME"] = grouped["PLAYER_NAME"].last()
    first_year = grouped["SEASON"].first().str[:4]
    last_year = grouped["SEASON"].last().str[:4].astype(int).add(1).astype(str)
    summed["TEAM"] = first_year + "–" + last_year
    return summed.reset_index()


def _qualifying_minutes(season_minutes: pd.Series) -> float:
    progress = min(1.0, float(season_minutes.max() or 0.0) / FULL_SEASON_LEADER_MINUTES)
    return SEASON_QUALIFYING_MINUTES * progress


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 0 else None


def _box(row: pd.Series) -> dict[str, float | None]:
    games = float(row["GP"])
    per_game = {key: _ratio(float(row[key.upper()]), games) for key in ("pts", "reb", "ast", "stl", "blk", "tov")}
    return {
        **per_game,
        "fg_pct": _ratio(row["FGM"], row["FGA"]),
        "fg3_pct": _ratio(row["FG3M"], row["FG3A"]),
        "ft_pct": _ratio(row["FTM"], row["FTA"]),
        "ts_pct": _ratio(row["PTS"], 2.0 * (row["FGA"] + FREE_THROW_TRIP * row["FTA"])),
    }


def _advanced(profile: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not profile:
        return {}
    return {
        metric["key"]: {"value": metric["value"], "display": metric["display"], "percentile": metric["percentile"]}
        for metric in profile["metrics"]
    }


def _badges(profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [
        {"id": badge["id"], "label": badge["label"], "tier": badge["tier"], "rank_text": badge["rank_text"]}
        for badge in player_badges(profile)[:BADGES_SHOWN]
    ]


def _row(row: pd.Series, season: str | None, value_index: dict, advanced_index: dict, roles: dict[int, str]) -> dict[str, Any] | None:
    player_id = int(row["PLAYER_ID"])
    value = winning_value_fields(value_index, player_id, season).get("possession_value")
    if value is None:
        return None
    role = roles.get(player_id)
    profile = advanced_profile_fields(advanced_index, player_id, season, role)
    games = float(row["GP"])
    return {
        "player_id": player_id,
        "player_name": str(row["PLAYER_NAME"]),
        "team": str(row["TEAM"] or "") or None,
        "role": role,
        "gp": int(games),
        "mpg": round(float(row["MIN"]) / games, 1) if games > 0 else 0.0,
        "minutes": int(float(row["MIN"])),
        "value": value["per36"],
        "value_raw": value["raw_per36"],
        "value_role": value["components"]["role"],
        "value_percentile": value["percentile"],
        "value_total": value["total"],
        "value_label": value["label"],
        "skills": {name: {"value": value["components"][name], "percentile": value["skill_ranks"][name]} for name in GAIN_SOURCES},
        "box": _box(row),
        "advanced": _advanced(profile),
        "badges": _badges(profile),
    }


def build_leaderboard(season_features: pd.DataFrame, season: str | None, value_index: dict, advanced_index: dict, roles: dict[int, str]) -> list[dict[str, Any]]:
    if season_features is None or season_features.empty:
        return []
    if season is None:
        totals = _career_totals(season_features)
        qualifying = CAREER_QUALIFYING_MINUTES
    else:
        totals = _totals(season_features[season_features["SEASON"].astype(str) == season])
        qualifying = _qualifying_minutes(totals["MIN"]) if not totals.empty else 0.0
    totals = totals[totals["MIN"] >= qualifying]
    rows = (_row(row, season, value_index, advanced_index, roles) for _, row in totals.iterrows())
    return [row for row in rows if row is not None]


def _sort_value(row: dict[str, Any], key: str) -> float | None:
    if key in VALUE_SORTS:
        return row[key]
    group, _, name = key.partition("_")
    if group == "skill":
        return row["skills"][name]["percentile"]
    if group == "box":
        return row["box"].get(name)
    metric = row["advanced"].get(name)
    return metric["percentile"] if metric else None


def _has_value(value: float | None) -> bool:
    return value is not None and not np.isnan(value)


def _tiebreak(row: dict[str, Any], key: str) -> float:
    group, _, name = key.partition("_")
    if group == "adv":
        return row["advanced"][name]["value"]
    if group == "skill":
        return row["skills"][name]["value"]
    return row["value"]


def sort_leaderboard(rows: list[dict[str, Any]], key: str, descending: bool) -> list[dict[str, Any]]:
    present, missing = [], []
    for row in rows:
        (present if _has_value(_sort_value(row, key)) else missing).append(row)
    present.sort(key=lambda row: (_sort_value(row, key), _tiebreak(row, key)), reverse=descending)
    missing.sort(key=lambda row: row["value"], reverse=True)
    return present + missing
