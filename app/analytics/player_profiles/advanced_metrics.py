from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

ROTATION_MINUTES = 1000.0
FULL_SEASON_LEADER_MINUTES = 2000.0
CAREER_POOL_MINUTES = 3000.0
KEY = ["PLAYER_ID", "SEASON"]


@dataclass(frozen=True)
class MetricSpec:
    key: str
    category: str
    label: str
    unit: str
    decimals: int
    direction: str
    stabilizes_at: int
    year_to_year: float
    first_season: int
    definition: str
    why: str
    compute: Callable[[pd.DataFrame], pd.Series]
    minutes_column: str = "MIN"


CATEGORIES = [
    {"key": "scoring", "label": "Scoring"},
    {"key": "playmaking", "label": "Playmaking"},
    {"key": "defense", "label": "Defense"},
    {"key": "rebounding", "label": "Rebounding"},
    {"key": "impact", "label": "Impact"},
]


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce")


def _ratio(numerator: pd.Series, denominator: pd.Series, scale: float = 1.0) -> pd.Series:
    return (scale * numerator / denominator.where(denominator > 0)).replace([np.inf, -np.inf], np.nan)


def _relative_true_shooting(frame: pd.DataFrame) -> pd.Series:
    pts, fga, fta = _num(frame, "PTS"), _num(frame, "FGA"), _num(frame, "FTA")
    shots = fga + 0.44 * fta
    league = frame.assign(_pts=pts, _shots=shots).groupby("SEASON")[["_pts", "_shots"]].transform("sum")
    return 100 * (_ratio(pts, 2 * shots) - _ratio(league["_pts"], 2 * league["_shots"]))


def _per_100(column: str) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda frame: _ratio(_num(frame, column), _num(frame, "poss"), 100.0)


def _column(column: str) -> Callable[[pd.DataFrame], pd.Series]:
    return lambda frame: _num(frame, column)


def _rim_points_saved(frame: pd.DataFrame) -> pd.Series:
    saved = 2.0 * _num(frame, "rim_contests") * _num(frame, "rim_dfg_saved") / 100.0
    return _ratio(saved, _num(frame, "tracking_minutes"), 36.0)


SPECS: list[MetricSpec] = [
    MetricSpec(
        key="usage",
        category="scoring",
        label="Usage",
        unit="%",
        decimals=1,
        direction="style",
        stabilizes_at=280,
        year_to_year=0.88,
        first_season=1996,
        definition="Share of the team's possessions that end with this player's shot, free throws or turnover while on the floor.",
        why="Tells you how much of the offense runs through them. On its own it is neither good nor bad.",
        compute=_column("nba_usg_pct"),
    ),
    MetricSpec(
        key="relative_ts",
        category="scoring",
        label="Shooting vs league",
        unit="pp",
        decimals=1,
        direction="higher",
        stabilizes_at=1180,
        year_to_year=0.61,
        first_season=1996,
        definition="True shooting percentage minus the league's that season, in percentage points. True shooting counts threes and free throws at their real value.",
        why="Teams built from efficient scorers win more the next season, even after accounting for generated points above average.",
        compute=_relative_true_shooting,
    ),
    MetricSpec(
        key="self_created",
        category="scoring",
        label="Self-created makes",
        unit="%",
        decimals=0,
        direction="style",
        stabilizes_at=310,
        year_to_year=0.86,
        first_season=1996,
        definition="Share of made field goals that came without an assist, from the play-by-play.",
        why="Separates players who make their own shot from finishers who need a passer.",
        compute=_column("unassisted_fgm_pct"),
    ),
    MetricSpec(
        key="rim_rate",
        category="scoring",
        label="Shots at the rim",
        unit="%",
        decimals=0,
        direction="style",
        stabilizes_at=120,
        year_to_year=0.90,
        first_season=1996,
        definition="Share of field-goal attempts taken in the restricted area, from shot locations.",
        why="Describes where the player gets their shots, the core of their scoring style.",
        compute=_column("rim_rate"),
    ),
    MetricSpec(
        key="free_throw_rate",
        category="scoring",
        label="Free throw rate",
        unit="",
        decimals=2,
        direction="higher",
        stabilizes_at=270,
        year_to_year=0.84,
        first_season=1996,
        definition="Free-throw attempts per field-goal attempt.",
        why="Getting to the line is pressure on the defense. It predicts next-season winning beyond generated points above average.",
        compute=lambda frame: _ratio(_num(frame, "FTA"), _num(frame, "FGA")),
    ),
    MetricSpec(
        key="three_volume",
        category="scoring",
        label="Threes per 100",
        unit="",
        decimals=1,
        direction="higher",
        stabilizes_at=190,
        year_to_year=0.91,
        first_season=1996,
        definition="Made threes per 100 possessions played.",
        why="Defenses have to guard made-three volume far from the rim, which opens the floor for everyone else.",
        compute=_per_100("FG3M"),
    ),
    MetricSpec(
        key="assist_rate",
        category="playmaking",
        label="Assist rate",
        unit="%",
        decimals=1,
        direction="higher",
        stabilizes_at=110,
        year_to_year=0.94,
        first_season=1996,
        definition="Share of teammates' made shots this player assisted while on the floor.",
        why="The most stable passing number there is, and teams with high-assist players win more the next season.",
        compute=_column("nba_ast_pct"),
    ),
    MetricSpec(
        key="hockey_assists",
        category="playmaking",
        label="Hockey assists per 36",
        unit="",
        decimals=1,
        direction="higher",
        stabilizes_at=500,
        year_to_year=0.79,
        first_season=2013,
        definition="Passes that led directly to an assist, per 36 minutes, from player tracking.",
        why="Credits the pass that breaks the defense even when someone else gets the assist.",
        compute=_column("secondary_ast_per36"),
    ),
    MetricSpec(
        key="turnover_rate",
        category="playmaking",
        label="Turnover rate",
        unit="%",
        decimals=1,
        direction="lower",
        stabilizes_at=670,
        year_to_year=0.72,
        first_season=1996,
        definition="Turnovers per 100 plays the player finishes, counting shots, free-throw trips, assists and turnovers.",
        why="Shows how safely a player handles their load, separate from how big that load is.",
        compute=_column("tov_pct"),
    ),
    MetricSpec(
        key="steal_rate",
        category="defense",
        label="Steals per 100",
        unit="",
        decimals=1,
        direction="higher",
        stabilizes_at=420,
        year_to_year=0.79,
        first_season=1996,
        definition="Steals per 100 possessions played, so slow and fast teams compare fairly.",
        why="Active hands carry over from year to year and predict team winning beyond generated points above average.",
        compute=_per_100("STL"),
    ),
    MetricSpec(
        key="block_rate",
        category="defense",
        label="Blocks per 100",
        unit="",
        decimals=1,
        direction="higher",
        stabilizes_at=150,
        year_to_year=0.90,
        first_season=1996,
        definition="Blocks per 100 possessions played.",
        why="The clearest box-score signal of rim protection, and very stable year to year.",
        compute=_per_100("BLK"),
    ),
    MetricSpec(
        key="rim_points_saved",
        category="defense",
        label="Points saved at the rim",
        unit="",
        decimals=2,
        direction="higher",
        stabilizes_at=860,
        year_to_year=0.69,
        first_season=2013,
        definition="Per 36 minutes: shots defended within six feet times how far below the shooters' usual percentage they made them, at two points a shot.",
        why="Measures rim protection directly, including the shots a big changes without blocking.",
        compute=_rim_points_saved,
    ),
    MetricSpec(
        key="deflections",
        category="defense",
        label="Deflections per 36",
        unit="",
        decimals=1,
        direction="higher",
        stabilizes_at=810,
        year_to_year=0.70,
        first_season=2015,
        definition="Passes and dribbles tipped by the defender per 36 minutes, from the NBA's hustle tracking.",
        why="Disruption beyond steals: deflections lead to turnovers and late-clock shots.",
        compute=_column("deflections_per36"),
    ),
    MetricSpec(
        key="charges",
        category="defense",
        label="Charges per 36",
        unit="",
        decimals=2,
        direction="higher",
        stabilizes_at=1040,
        year_to_year=0.64,
        first_season=2016,
        definition="Offensive fouls drawn by taking a charge, per 36 minutes, from hustle tracking.",
        why="Each charge is a forced turnover and a foul on the ball handler.",
        compute=_column("charges_per36"),
    ),
    MetricSpec(
        key="offensive_rebound_rate",
        category="rebounding",
        label="Offensive rebound rate",
        unit="%",
        decimals=1,
        direction="higher",
        stabilizes_at=100,
        year_to_year=0.94,
        first_season=1996,
        definition="Share of available offensive rebounds the player grabbed while on the floor.",
        why="Measures second chances created per opportunity, not just raw totals from heavy minutes.",
        compute=_column("nba_oreb_pct"),
    ),
    MetricSpec(
        key="defensive_rebound_rate",
        category="rebounding",
        label="Defensive rebound rate",
        unit="%",
        decimals=1,
        direction="higher",
        stabilizes_at=125,
        year_to_year=0.92,
        first_season=1996,
        definition="Share of available defensive rebounds the player grabbed while on the floor.",
        why="Ending the other team's possession is part of defense; this measures it per chance.",
        compute=_column("nba_dreb_pct"),
    ),
]


def _season_progress_mask(frame: pd.DataFrame, minutes: pd.Series) -> pd.Series:
    progress = (minutes.groupby(frame["SEASON"]).transform("max") / FULL_SEASON_LEADER_MINUTES).clip(upper=1.0)
    return minutes >= ROTATION_MINUTES * progress


def _stabilized(values: pd.Series, minutes: pd.Series, pool_mean: pd.Series, k: float) -> pd.Series:
    m = minutes.clip(lower=0).fillna(0.0)
    return (m * values + k * pool_mean) / (m + k)


def _percentile_in_pool(values: pd.Series, pool_mask: pd.Series, groups: pd.Series) -> pd.Series:
    out = pd.Series(np.nan, index=values.index)
    for _, index in values.groupby(groups).groups.items():
        group_values = values.loc[index]
        pool = np.sort(group_values[pool_mask.loc[index] & group_values.notna()].to_numpy())
        if pool.size < 10:
            continue
        valid = group_values.notna()
        ranks = np.searchsorted(pool, group_values[valid].to_numpy(), side="right")
        out.loc[group_values[valid].index] = 100.0 * ranks / pool.size
    return out


def build_advanced_frame(season_features: pd.DataFrame, pbp_features: pd.DataFrame, roles: dict[int, str]) -> pd.DataFrame:
    frame = season_features.copy()
    frame["SEASON"] = frame["SEASON"].astype(str)
    frame = frame.merge(pbp_features, on=KEY, how="left")
    frame["ROLE"] = frame["PLAYER_ID"].map(roles).fillna("Unknown")
    frame["SEASON_START"] = frame["SEASON"].str[:4].astype(int)
    minutes = _num(frame, "MIN")
    rotation = _season_progress_mask(frame, minutes)
    for spec in SPECS:
        raw = spec.compute(frame)
        raw = raw.where(frame["SEASON_START"] >= spec.first_season)
        spec_minutes = _num(frame, spec.minutes_column).fillna(minutes) if spec.minutes_column != "MIN" else minutes
        pool_mean = raw.where(rotation).groupby(frame["SEASON"]).transform("mean")
        stable = _stabilized(raw, spec_minutes, pool_mean, spec.stabilizes_at)
        frame[f"adv_{spec.key}"] = raw
        frame[f"adv_{spec.key}_stable"] = stable.where(raw.notna())
        frame[f"adv_{spec.key}_minutes"] = spec_minutes.where(raw.notna())
        frame[f"adv_{spec.key}_pct"] = _percentile_in_pool(stable.where(raw.notna()), rotation, frame["SEASON"])
        frame[f"adv_{spec.key}_role_pct"] = _percentile_in_pool(
            stable.where(raw.notna()), rotation, frame["SEASON"] + "|" + frame["ROLE"]
        )
    return frame


def _career_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec in SPECS:
        raw_col, min_col = f"adv_{spec.key}", f"adv_{spec.key}_minutes"
        valid = frame[["PLAYER_ID", "ROLE", raw_col, min_col]].dropna()
        valid = valid[valid[min_col] > 0]
        if valid.empty:
            continue
        weighted = valid.assign(_wx=valid[raw_col] * valid[min_col])
        grouped = weighted.groupby("PLAYER_ID").agg(_wx=("_wx", "sum"), _m=(min_col, "sum"), ROLE=("ROLE", "first"))
        grouped["value"] = grouped["_wx"] / grouped["_m"]
        pool = grouped["_m"] >= CAREER_POOL_MINUTES
        pool_mean = grouped.loc[pool, "value"].mean()
        stable = (grouped["_m"] * grouped["value"] + spec.stabilizes_at * pool_mean) / (grouped["_m"] + spec.stabilizes_at)
        grouped["pct"] = _percentile_in_pool(stable, pool, pd.Series("all", index=grouped.index))
        grouped["role_pct"] = _percentile_in_pool(stable, pool, grouped["ROLE"])
        grouped["metric"] = spec.key
        grouped["career_minutes"] = grouped["_m"]
        rows.append(grouped.reset_index()[["PLAYER_ID", "metric", "value", "career_minutes", "pct", "role_pct"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _format(spec: MetricSpec, value: float) -> str:
    text = f"{value:.{spec.decimals}f}"
    if spec.unit == "pp":
        return f"{'+' if value > 0 else ''}{text}"
    if spec.unit == "%":
        return f"{text}%"
    return text


SPEC_BY_KEY = {spec.key: spec for spec in SPECS}
SPEC_ORDER = {spec.key: i for i, spec in enumerate(SPECS)}


def _metric_record(spec: MetricSpec, value: float, minutes: float, pct: float, role_pct: float) -> dict[str, Any]:
    reliability = float(minutes) / (float(minutes) + spec.stabilizes_at) if minutes and minutes > 0 else 0.0
    return {
        "key": spec.key,
        "value": round(float(value), 4),
        "display": _format(spec, float(value)),
        "percentile": None if pct is None or pd.isna(pct) else round(float(pct), 1),
        "role_percentile": None if role_pct is None or pd.isna(role_pct) else round(float(role_pct), 1),
        "reliability": round(reliability, 3),
    }


def _metric_payload(record: dict[str, Any]) -> dict[str, Any]:
    spec = SPEC_BY_KEY[record["key"]]
    return {
        "key": spec.key,
        "category": spec.category,
        "label": spec.label,
        "value": record["value"],
        "display": record["display"],
        "unit": spec.unit,
        "direction": spec.direction,
        "percentile": record["percentile"],
        "role_percentile": record["role_percentile"],
        "reliability": record["reliability"],
        "stabilizes_at": spec.stabilizes_at,
        "year_to_year": spec.year_to_year,
        "definition": spec.definition,
        "why": spec.why,
    }


def build_advanced_index(season_features: pd.DataFrame, pbp_features: pd.DataFrame, roles: dict[int, str]) -> dict[str, Any]:
    frame = build_advanced_frame(season_features, pbp_features, roles)
    seasons: dict[str, list[dict[str, Any]]] = {}
    for row in frame.itertuples(index=False):
        record = row._asdict()
        metrics = []
        for spec in SPECS:
            value = record.get(f"adv_{spec.key}")
            if value is None or pd.isna(value):
                continue
            metrics.append(
                _metric_record(
                    spec,
                    value,
                    record.get(f"adv_{spec.key}_minutes"),
                    record.get(f"adv_{spec.key}_pct"),
                    record.get(f"adv_{spec.key}_role_pct"),
                )
            )
        seasons[f"{int(record['PLAYER_ID'])}|{record['SEASON']}"] = metrics
    careers: dict[str, list[dict[str, Any]]] = {}
    career = _career_frame(frame)
    for row in career.itertuples(index=False):
        careers.setdefault(str(int(row.PLAYER_ID)), []).append(
            _metric_record(SPEC_BY_KEY[row.metric], row.value, row.career_minutes, row.pct, row.role_pct)
        )
    return {"seasons": seasons, "careers": careers}


def _notes(metrics: list[dict[str, Any]], season_start: int | None) -> list[dict[str, str]]:
    present = {m["key"] for m in metrics}
    notes = []
    for category in CATEGORIES:
        missing = [s for s in SPECS if s.category == category["key"] and s.key not in present and (season_start is None or season_start < s.first_season)]
        if missing:
            first = min(s.first_season for s in missing)
            notes.append({"category": category["key"], "text": f"Tracking numbers start in {first}-{str(first + 1)[-2:]}."})
    return notes


def advanced_profile_fields(index: dict[str, Any], player_id: int | str, season: str | None, role: str | None) -> dict[str, Any] | None:
    if season:
        records = index["seasons"].get(f"{int(player_id)}|{season}", [])
        season_start = int(season[:4])
    else:
        records = index["careers"].get(str(int(player_id)), [])
        season_start = None
    if not records:
        return None
    records = sorted((r for r in records if r["key"] in SPEC_BY_KEY), key=lambda r: SPEC_ORDER[r["key"]])
    metrics = [_metric_payload(record) for record in records]
    used = {m["category"] for m in metrics}
    return {
        "scope": "season" if season else "career",
        "role": role,
        "categories": [c for c in CATEGORIES if c["key"] in used],
        "metrics": metrics,
        "notes": _notes(metrics, season_start) if season else [],
    }
