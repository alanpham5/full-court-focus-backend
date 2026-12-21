from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

FACTORS = (
    ("shooting", "Shooting", "EFG_PCT", "OPP_EFG_PCT", "effective FG%"),
    ("turnovers", "Turnovers", "TM_TOV_PCT", "OPP_TOV_PCT", "of plays end in a turnover"),
    ("rebounding", "Offensive rebounds", "OREB_PCT", "OPP_OREB_PCT", "of misses rebounded"),
    ("free_throws", "Free throws", "FTA_RATE", "OPP_FTA_RATE", "free throws per shot"),
)

STYLE_METRICS = (
    ("pace", "Pace", "possessions per 48 minutes", "Plays fast", "Plays slow"),
    ("three_rate", "Three-point rate", "of shots from three", "Lives behind the arc", "Rarely shoots threes"),
    ("paint_points", "Paint scoring", "paint points per game", "Attacks the paint", "Stays outside"),
    ("ball_movement", "Ball movement", "of baskets assisted", "Shares the ball", "Isolation heavy"),
    ("free_throw_rate", "Getting to the line", "free throws per shot", "Lives at the line", "Rarely gets to the line"),
    ("offensive_glass", "Offensive glass", "of own misses rebounded", "Crashes the glass", "Gets back on defense"),
)

PERCENT_STYLES = {"three_rate", "ball_movement", "offensive_glass"}
CONTRIBUTOR_LIMIT = 8


def _season_mean(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby("SEASON")[column].transform("mean")


def _season_rank(frame: pd.DataFrame, column: str, ascending: bool = False) -> pd.Series:
    return frame.groupby("SEASON")[column].rank(ascending=ascending, method="min")


def _fit_points(deltas: np.ndarray, target: np.ndarray) -> np.ndarray:
    usable = np.isfinite(deltas).all(axis=1) & np.isfinite(target)
    coefficients, *_ = np.linalg.lstsq(deltas[usable], target[usable], rcond=None)
    return coefficients


def _prepare(teams: pd.DataFrame, factors: pd.DataFrame | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = teams.copy()
    frame["SEASON"] = frame["SEASON"].astype(str)
    frame["GAMES"] = (frame["W"] + frame["L"]).astype(float)
    if factors is not None and not factors.empty:
        frame = frame.merge(
            factors.drop(columns=["EFG_PCT", "OREB_PCT", "TM_TOV_PCT", "FTA_RATE"], errors="ignore").rename(columns={"GP": "FF_GP"}),
            on=["TEAM_ID", "SEASON"],
            how="left",
        )
        own = factors[["TEAM_ID", "SEASON", "EFG_PCT", "TM_TOV_PCT", "OREB_PCT", "FTA_RATE"]].add_prefix("FF_").rename(columns={"FF_TEAM_ID": "TEAM_ID", "FF_SEASON": "SEASON"})
        frame = frame.merge(own, on=["TEAM_ID", "SEASON"], how="left")
        for column in ("EFG_PCT", "TM_TOV_PCT", "OREB_PCT", "FTA_RATE"):
            frame[column] = frame[f"FF_{column}"].fillna(frame[column])

    frame["league_off"] = _season_mean(frame, "OFF_RATING")
    frame["league_def"] = _season_mean(frame, "DEF_RATING")
    frame["off_vs_league"] = frame["OFF_RATING"] - frame["league_off"]
    frame["def_vs_league"] = frame["league_def"] - frame["DEF_RATING"]
    frame["net_rank"] = _season_rank(frame, "NET_RATING")
    frame["off_rank"] = _season_rank(frame, "OFF_RATING")
    frame["def_rank"] = _season_rank(frame, "DEF_RATING", ascending=True)
    frame["teams_in_season"] = frame.groupby("SEASON")["TEAM_ID"].transform("count")
    complete = frame["GAMES"] >= 70
    ordered = np.sort(frame.loc[complete, "NET_RATING"].to_numpy())
    frame["net_all_time_pct"] = 100.0 * np.searchsorted(ordered, frame["NET_RATING"].to_numpy(), side="right") / max(len(ordered), 1)
    slope, intercept = np.polyfit(frame.loc[complete, "NET_RATING"], frame.loc[complete, "W_PCT"], 1)
    frame["expected_win_pct"] = (intercept + slope * frame["NET_RATING"]).clip(0, 1)

    models: dict[str, Any] = {"win_slope": float(slope), "win_intercept": float(intercept)}
    has_factors = "OPP_EFG_PCT" in frame.columns
    off_cols = [own for _, _, own, _, _ in FACTORS]
    for column in off_cols:
        frame[f"d_{column}"] = frame[column] - _season_mean(frame, column)
    models["offense"] = _fit_points(frame[[f"d_{c}" for c in off_cols]].to_numpy(float), frame["off_vs_league"].to_numpy(float))
    if has_factors:
        opp_cols = [opp for _, _, _, opp, _ in FACTORS]
        for column in opp_cols:
            frame[f"d_{column}"] = frame[column] - _season_mean(frame, column)
        models["defense"] = _fit_points(frame[[f"d_{c}" for c in opp_cols]].to_numpy(float), -frame["def_vs_league"].to_numpy(float))

    frame["three_rate"] = frame["FG3A"] / frame["FGA"]
    style_source = {
        "pace": "PACE",
        "three_rate": "three_rate",
        "paint_points": "PTS_PAINT",
        "ball_movement": "AST_PCT",
        "free_throw_rate": "FTA_RATE",
        "offensive_glass": "OREB_PCT",
    }
    for key, column in style_source.items():
        frame[f"style_{key}"] = frame[column]
        frame[f"style_{key}_league"] = _season_mean(frame, column)
        frame[f"style_{key}_rank"] = _season_rank(frame, column)
    return frame, models


def _factor_rows(row: pd.Series, coefficients: np.ndarray, side: str) -> list[dict[str, Any]]:
    rows = []
    for (key, label, own, opp, unit), coefficient in zip(FACTORS, coefficients):
        column = own if side == "offense" else opp
        value = row.get(column)
        delta = row.get(f"d_{column}")
        if value is None or pd.isna(value) or pd.isna(delta):
            continue
        points = float(coefficient * delta)
        rows.append(
            {
                "key": key,
                "label": label,
                "unit": unit,
                "value": round(float(value), 4),
                "league": round(float(value - delta), 4),
                "points": round(points if side == "offense" else -points, 2),
            }
        )
    return rows


def _roster_values(player_values: pd.DataFrame, factors: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    abbreviations = factors.dropna(subset=["TEAM_ABBREVIATION"])[["TEAM_ID", "SEASON", "TEAM_ABBREVIATION"]]
    joined = player_values.merge(abbreviations, on=["SEASON", "TEAM_ABBREVIATION"], how="inner")
    joined = joined[joined["MIN"] > 0].copy()
    weighted = (joined["pva_per36"] * joined["MIN"]).groupby(joined["SEASON"]).sum()
    minutes = joined["MIN"].groupby(joined["SEASON"]).sum()
    joined["average_per36"] = joined["SEASON"].map(weighted / minutes)
    joined["generated_total"] = joined["pva_per36"] * joined["MIN"] / 36.0
    joined["average_total"] = joined["average_per36"] * joined["MIN"] / 36.0
    return {(str(int(team_id)), season): group for (team_id, season), group in joined.groupby(["TEAM_ID", "SEASON"])}


def _contributors(roster: pd.DataFrame, team_games: float) -> dict[str, Any]:
    if roster is None or roster.empty:
        return {"players": [], "rest": None, "roster_per_game": None, "average_roster_per_game": None, "average_per36": None}
    games = max(team_games, 1.0)
    ranked = roster.sort_values("MIN", ascending=False)
    shown = ranked.head(CONTRIBUTOR_LIMIT)
    rest = ranked.iloc[CONTRIBUTOR_LIMIT:]
    players = [
        {
            "player_id": int(p.PLAYER_ID),
            "name": str(p.PLAYER_NAME),
            "minutes": int(p.MIN),
            "games": int(p.GP),
            "per36": round(float(p.pva_per36), 2),
            "per_game": round(float(p.generated_total / max(p.GP, 1)), 2),
            "minutes_share": round(min(float(p.MIN / (games * 240.0)), 0.2), 3),
        }
        for p in shown.itertuples()
    ]
    players.sort(key=lambda p: p["per_game"], reverse=True)
    return {
        "players": players,
        "rest": {"count": int(len(rest)), "per_game": round(float(rest["generated_total"].sum() / games), 2)} if len(rest) else None,
        "roster_per_game": round(float(roster["generated_total"].sum() / games), 2),
        "average_roster_per_game": round(float(roster["average_total"].sum() / games), 2),
        "average_per36": round(float(roster["average_per36"].iloc[0]), 2),
    }


def build_team_report_index(teams: pd.DataFrame, factors: pd.DataFrame | None, player_values: pd.DataFrame | None) -> dict[str, dict[str, Any]]:
    if teams is None or teams.empty:
        return {}
    frame, models = _prepare(teams, factors)
    rosters: dict[tuple[str, str], pd.DataFrame] = {}
    if player_values is not None and factors is not None and "TEAM_ABBREVIATION" in factors.columns:
        rosters = _roster_values(player_values, factors)

    index: dict[str, dict[str, Any]] = {}
    for row in frame.itertuples(index=False):
        series = pd.Series(row._asdict())
        team_id = str(int(series["TEAM_ID"]))
        season = str(series["SEASON"])
        games = float(series["GAMES"])
        offense = _factor_rows(series, models["offense"], "offense")
        defense = _factor_rows(series, models["defense"], "defense") if "defense" in models else []
        style = []
        for key, label, unit, high, low in STYLE_METRICS:
            value = series.get(f"style_{key}")
            if value is None or pd.isna(value):
                continue
            style.append(
                {
                    "key": key,
                    "label": label,
                    "unit": unit,
                    "percent": key in PERCENT_STYLES,
                    "value": round(float(value), 4),
                    "league": round(float(series[f"style_{key}_league"]), 4),
                    "rank": int(series[f"style_{key}_rank"]),
                    "high": high,
                    "low": low,
                }
            )
        index[f"{team_id}:{season}"] = {
            "teams_in_season": int(series["teams_in_season"]),
            "quality": {
                "net_rating": round(float(series["NET_RATING"]), 1),
                "net_rank": int(series["net_rank"]),
                "net_all_time_percentile": round(float(series["net_all_time_pct"]), 1),
                "offense_rating": round(float(series["OFF_RATING"]), 1),
                "offense_vs_league": round(float(series["off_vs_league"]), 1),
                "offense_rank": int(series["off_rank"]),
                "defense_rating": round(float(series["DEF_RATING"]), 1),
                "defense_vs_league": round(float(series["def_vs_league"]), 1),
                "defense_rank": int(series["def_rank"]),
                "games": int(games),
                "wins": int(series["W"]),
                "expected_wins": round(float(series["expected_win_pct"] * games), 1),
                "pace": round(float(series["PACE"]), 1),
                "margin_per_game": round(float(series["NET_RATING"] * series["PACE"] / 100.0), 1),
            },
            "factors": {
                "offense": offense,
                "defense": defense,
                "offense_other": round(float(series["off_vs_league"]) - sum(f["points"] for f in offense), 2),
                "defense_other": round(float(series["def_vs_league"]) - sum(f["points"] for f in defense), 2) if defense else None,
            },
            "style": style,
            "contributors": _contributors(rosters.get((team_id, season)), games),
        }
    return index
