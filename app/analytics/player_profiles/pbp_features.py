from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["PLAYER_ID", "SEASON"]
SHOT_ZONES = {
    "restricted_area": "Restricted Area",
    "paint": "In The Paint (Non-RA)",
    "midrange": "Mid-Range",
    "left_corner3": "Left Corner 3",
    "right_corner3": "Right Corner 3",
    "above_break3": "Above the Break 3",
}
PLAY_TYPE_LABELS = {
    "isolation": "Isolation",
    "prballhandler": "Pick-and-roll handler",
    "prrollman": "Pick-and-roll roller",
    "postup": "Post-up",
    "spotup": "Spot-up",
    "handoff": "Handoff",
    "cut": "Cut",
    "offscreen": "Off-screen",
    "transition": "Transition",
    "offrebound": "Putback",
}


def _safe_div(numerator, denominator):
    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")
    return (numerator / denominator.where(denominator > 0)).replace([np.inf, -np.inf], np.nan)


def _read(season_dir: Path, name: str) -> pd.DataFrame | None:
    path = season_dir / f"{name}.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    return frame if len(frame) else None


def _with_key(frame: pd.DataFrame, season: str, id_column: str = "PLAYER_ID") -> pd.DataFrame:
    frame = frame.rename(columns={id_column: "PLAYER_ID"}).copy()
    frame["PLAYER_ID"] = frame["PLAYER_ID"].astype(int)
    frame["SEASON"] = season
    return frame


def _scoring(season_dir: Path, season: str) -> pd.DataFrame | None:
    frame = _read(season_dir, "scoring")
    if frame is None:
        return None
    frame = _with_key(frame, season)
    out = frame[KEY].copy()
    out["unassisted_fgm_pct"] = 100 * pd.to_numeric(frame["PCT_UAST_FGM"], errors="coerce")
    out["unassisted_3pm_pct"] = 100 * pd.to_numeric(frame["PCT_UAST_3PM"], errors="coerce")
    out["paint_pts_pct"] = 100 * pd.to_numeric(frame["PCT_PTS_PAINT"], errors="coerce")
    out["fastbreak_pts_pct"] = 100 * pd.to_numeric(frame["PCT_PTS_FB"], errors="coerce")
    out["scoring_fgm"] = pd.to_numeric(frame["FGM"], errors="coerce")
    return out


def _zones(season_dir: Path, season: str) -> pd.DataFrame | None:
    frame = _read(season_dir, "shot_zones")
    if frame is None:
        return None
    frame = _with_key(frame, season)
    zone = lambda name, stat: pd.to_numeric(frame[f"{name} {stat}"], errors="coerce").fillna(0.0)
    zones = ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Corner 3", "Above the Break 3"]
    total_fga = sum(zone(z, "FGA") for z in zones)
    out = frame[KEY].copy()
    out["zone_fga"] = total_fga
    out["rim_fga"] = zone("Restricted Area", "FGA")
    out["rim_fgm"] = zone("Restricted Area", "FGM")
    out["rim_rate"] = 100 * _safe_div(out["rim_fga"], total_fga)
    out["midrange_rate"] = 100 * _safe_div(zone("Mid-Range", "FGA"), total_fga)
    out["short_mid_rate"] = 100 * _safe_div(zone("In The Paint (Non-RA)", "FGA"), total_fga)
    three_fga = zone("Corner 3", "FGA") + zone("Above the Break 3", "FGA")
    out["corner3_share"] = 100 * _safe_div(zone("Corner 3", "FGA"), three_fga)
    out["rim_fg_pct"] = 100 * _safe_div(out["rim_fgm"], out["rim_fga"])
    for key, name in SHOT_ZONES.items():
        made, attempts = zone(name, "FGM"), zone(name, "FGA")
        out[f"zone_{key}_fgm"] = made
        out[f"zone_{key}_fga"] = attempts
        out[f"zone_{key}_lg_pct"] = made.sum() / attempts.sum() if attempts.sum() > 0 else np.nan
        out[f"zone_{key}_lg_share"] = attempts.sum() / total_fga.sum() if total_fga.sum() > 0 else np.nan
    return out


def _advanced(season_dir: Path, season: str) -> pd.DataFrame | None:
    frame = _read(season_dir, "advanced")
    if frame is None:
        return None
    frame = _with_key(frame, season)
    num = lambda c: pd.to_numeric(frame[c], errors="coerce")
    out = frame[KEY].copy()
    out["nba_usg_pct"] = 100 * num("USG_PCT")
    out["nba_ast_pct"] = 100 * num("AST_PCT")
    out["nba_oreb_pct"] = 100 * num("OREB_PCT")
    out["nba_dreb_pct"] = 100 * num("DREB_PCT")
    out["tov_pct"] = num("TM_TOV_PCT")
    out["pie"] = 100 * num("PIE")
    out["on_court_net"] = num("NET_RATING")
    out["poss"] = num("POSS")
    return out


def _onoff(season_dir: Path, season: str) -> pd.DataFrame | None:
    frames = [pd.read_parquet(p) for p in sorted(season_dir.glob("onoff_*.parquet"))]
    frames = [f for f in frames if len(f)]
    if not frames:
        return None
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.rename(columns={"VS_PLAYER_ID": "PLAYER_ID"})
    frame["PLAYER_ID"] = frame["PLAYER_ID"].astype(int)
    for column in ("MIN", "NET_RATING", "OFF_RATING", "DEF_RATING"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    status = frame["COURT_STATUS"].astype(str).str.lower()
    on = frame[status == "on"].set_index(["PLAYER_ID", "TEAM_ID"])
    off = frame[status == "off"].set_index(["PLAYER_ID", "TEAM_ID"])
    joined = on[["MIN", "NET_RATING", "OFF_RATING", "DEF_RATING"]].join(
        off[["MIN", "NET_RATING", "OFF_RATING", "DEF_RATING"]], lsuffix="_on", rsuffix="_off", how="inner"
    )
    joined["weight"] = 1.0 / (1.0 / joined["MIN_on"].clip(lower=1) + 1.0 / joined["MIN_off"].clip(lower=1))
    joined["net_diff"] = joined["NET_RATING_on"] - joined["NET_RATING_off"]
    joined["off_diff"] = joined["OFF_RATING_on"] - joined["OFF_RATING_off"]
    joined["def_diff"] = joined["DEF_RATING_off"] - joined["DEF_RATING_on"]
    joined = joined.reset_index()
    grouped = joined.groupby("PLAYER_ID")
    weight_sum = grouped["weight"].sum()
    out = pd.DataFrame(
        {
            "on_off_net": grouped.apply(lambda g: np.average(g["net_diff"], weights=g["weight"]), include_groups=False),
            "on_off_offense": grouped.apply(lambda g: np.average(g["off_diff"], weights=g["weight"]), include_groups=False),
            "on_off_defense": grouped.apply(lambda g: np.average(g["def_diff"], weights=g["weight"]), include_groups=False),
            "on_off_minutes": weight_sum,
        }
    ).reset_index()
    out["SEASON"] = season
    return out


def _tracking(season_dir: Path, season: str) -> pd.DataFrame | None:
    parts = {}
    for name in ("drives", "passing", "catchshoot", "pullupshot", "possessions"):
        frame = _read(season_dir, f"tracking_{name}")
        if frame is not None:
            parts[name] = _with_key(frame, season).drop_duplicates(KEY).set_index(KEY)
    if not parts:
        return None
    base = next(iter(parts.values()))
    minutes = pd.to_numeric(base["MIN"], errors="coerce")
    per36 = lambda series: 36 * _safe_div(series, minutes.reindex(series.index))
    num = lambda part, column: pd.to_numeric(parts[part][column], errors="coerce") if part in parts else pd.Series(dtype=float)
    out = pd.DataFrame(index=base.index)
    out["tracking_minutes"] = minutes
    if "drives" in parts:
        out["drives_per36"] = per36(num("drives", "DRIVES"))
        out["drive_pts_per_drive"] = _safe_div(num("drives", "DRIVE_PTS"), num("drives", "DRIVES"))
    if "passing" in parts:
        out["potential_ast_per36"] = per36(num("passing", "POTENTIAL_AST"))
        out["ast_pts_created_per36"] = per36(num("passing", "AST_PTS_CREATED"))
        out["secondary_ast_per36"] = per36(num("passing", "SECONDARY_AST"))
        out["ast_per_pass_pct"] = 100 * _safe_div(num("passing", "AST"), num("passing", "PASSES_MADE"))
    if "possessions" in parts:
        touches = num("possessions", "TOUCHES")
        out["touches_per36"] = per36(touches)
        out["sec_per_touch"] = num("possessions", "AVG_SEC_PER_TOUCH")
        out["drib_per_touch"] = num("possessions", "AVG_DRIB_PER_TOUCH")
        out["pts_per_touch"] = num("possessions", "PTS_PER_TOUCH")
    if "pullupshot" in parts and "catchshoot" in parts:
        pull_fga = num("pullupshot", "PULL_UP_FGA")
        catch_fga = num("catchshoot", "CATCH_SHOOT_FGA")
        out["pull_up_fga"] = pull_fga
        out["catch_shoot_fga"] = catch_fga
        out["pull_up_share"] = 100 * _safe_div(pull_fga, pull_fga + catch_fga)
        out["pull_up_efg"] = 100 * num("pullupshot", "PULL_UP_EFG_PCT")
        out["catch_shoot_efg"] = 100 * num("catchshoot", "CATCH_SHOOT_EFG_PCT")
        out["catch_shoot_3pa"] = num("catchshoot", "CATCH_SHOOT_FG3A")
    return out.reset_index()


def _rim_defense(season_dir: Path, season: str) -> pd.DataFrame | None:
    frame = _read(season_dir, "rim_defense")
    if frame is None:
        return None
    frame = _with_key(frame, season, "CLOSE_DEF_PERSON_ID").drop_duplicates(KEY)
    out = frame[KEY].copy()
    out["rim_contests"] = pd.to_numeric(frame["FGA_LT_06"], errors="coerce")
    out["rim_dfg_pct"] = 100 * pd.to_numeric(frame["LT_06_PCT"], errors="coerce")
    out["rim_dfg_expected"] = 100 * pd.to_numeric(frame["NS_LT_06_PCT"], errors="coerce")
    out["rim_dfg_saved"] = out["rim_dfg_expected"] - out["rim_dfg_pct"]
    return out


def _hustle(season_dir: Path, season: str) -> pd.DataFrame | None:
    frame = _read(season_dir, "hustle")
    if frame is None:
        return None
    frame = _with_key(frame, season).drop_duplicates(KEY)
    minutes = pd.to_numeric(frame["MIN"], errors="coerce")
    per36 = lambda column: 36 * _safe_div(frame[column], minutes)
    out = frame[KEY].copy()
    out["hustle_minutes"] = minutes
    out["deflections_per36"] = per36("DEFLECTIONS")
    out["contests_per36"] = per36("CONTESTED_SHOTS")
    out["screen_assists_per36"] = per36("SCREEN_ASSISTS")
    out["charges_per36"] = per36("CHARGES_DRAWN")
    out["loose_balls_per36"] = per36("LOOSE_BALLS_RECOVERED")
    out["box_outs_per36"] = per36("BOX_OUTS")
    return out


def _play_types(season_dir: Path, season: str) -> pd.DataFrame | None:
    rows = []
    for key in PLAY_TYPE_LABELS:
        frame = _read(season_dir, f"playtype_{key}")
        if frame is None:
            continue
        frame = _with_key(frame, season)
        frame["PLAY_TYPE_KEY"] = key
        rows.append(frame[KEY + ["PLAY_TYPE_KEY", "POSS", "PTS"]])
    if not rows:
        return None
    long = pd.concat(rows, ignore_index=True)
    long["POSS"] = pd.to_numeric(long["POSS"], errors="coerce").fillna(0.0)
    long["PTS"] = pd.to_numeric(long["PTS"], errors="coerce").fillna(0.0)
    long = long.groupby(KEY + ["PLAY_TYPE_KEY"], as_index=False)[["POSS", "PTS"]].sum()
    total = long.groupby(KEY)["POSS"].transform("sum")
    long["freq"] = 100 * _safe_div(long["POSS"], total)
    long["ppp"] = _safe_div(long["PTS"], long["POSS"])
    freq = long.pivot_table(index=KEY, columns="PLAY_TYPE_KEY", values="freq").add_prefix("pt_freq_")
    ppp = long.pivot_table(index=KEY, columns="PLAY_TYPE_KEY", values="ppp").add_prefix("pt_ppp_")
    poss = long.pivot_table(index=KEY, columns="PLAY_TYPE_KEY", values="POSS").add_prefix("pt_poss_")
    out = pd.concat([freq, ppp, poss], axis=1).reset_index()
    out["pt_total_poss"] = out[[c for c in out.columns if c.startswith("pt_poss_")]].sum(axis=1)
    return out


SECTIONS = (_scoring, _zones, _advanced, _onoff, _tracking, _rim_defense, _hustle, _play_types)


def build_pbp_features(raw_dir: Path) -> pd.DataFrame:
    seasons = []
    for season_dir in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
        season = season_dir.name
        merged: pd.DataFrame | None = None
        for section in SECTIONS:
            part = section(season_dir, season)
            if part is None:
                continue
            part = part.drop_duplicates(KEY)
            merged = part if merged is None else merged.merge(part, on=KEY, how="outer")
        if merged is not None:
            seasons.append(merged)
    return pd.concat(seasons, ignore_index=True) if seasons else pd.DataFrame(columns=KEY)
