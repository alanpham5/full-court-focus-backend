from __future__ import annotations

import gzip
import json
import re
import unicodedata
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegressionCV, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from analytics.player_profiles.archetypes import height_bucket
from analytics.player_profiles.features import height_to_inches
from config import DATA_STATIC_DIR

PROSPECT_MODEL_PATH = DATA_STATIC_DIR / "prospect_model.json.gz"
HISTORICAL_DIR = DATA_STATIC_DIR.parent / "historical"

FREE_THROW_TRIP = 0.44
USAGE_EFFICIENCY_RELIEF = 0.012
POSSESSION_CREDIT = {"AST": 0.75, "OREB": 0.5, "DREB": 0.25, "STL": 1.0, "BLK": 1.0, "PF": -0.5}
SKILL_PARTS = {
    "scoring": ("volume", "efficiency"),
    "playmaking": ("assists",),
    "rebounding": ("offensive", "defensive"),
    "defense": ("blocks", "steals", "fouls"),
}
COMPONENTS = ("scoring", "playmaking", "ball_security", "rebounding", "defense")
RANKED_COMPONENTS = ("scoring", "playmaking", "rebounding", "defense", "ball_security")
RANK_PRIOR_MINUTES = 300.0
BOX_COLUMNS = ("GP", "MIN", "PTS", "FGM", "FGA", "3PM", "3PA", "FTM", "FTA", "OFF", "DEF", "TRB", "AST", "STL", "BLK", "TOV", "PF")

OUTCOME_SEASONS = 4
ROTATION_CAREER_MINUTES = 4000
FLOOR_SEASON_MINUTES = 250
FLOOR_QUANTILE = 0.05
PART_FEATURES = tuple(f"{skill}.{part}" for skill, parts in SKILL_PARTS.items() for part in parts) + ("ball_security",)
CONTEXT_FEATURES = ("age", "height_in", "weight", "MIN", "GP", "college")
ROSTER_FEATURES = ("drafted_teammates", "minutes_x_teammates")
DRAFT_SLOTS = 60
PROJECTION_FEATURES = PART_FEATURES + CONTEXT_FEATURES + ROSTER_FEATURES
SHOOTING_FEATURES = ("ft_pct", "fg3a_rate", "fg3_pct", "fta_rate")
RATE_FEATURES = ("PTS36", "3PM36", "AST36", "TRB36", "OREB36", "DREB36", "STL36", "BLK36", "PF36", "TOV36")
SHAPE_FEATURES = ("age_squared", "age_x_production", "bmi", "season_minutes")
BOOSTED_FEATURES = PROJECTION_FEATURES + SHOOTING_FEATURES + RATE_FEATURES + SHAPE_FEATURES
DRIVER_GROUPS = {
    "age": ("age", "age_squared", "age_x_production"),
    "size": ("height_in", "weight", "bmi"),
    "workload": ("MIN", "GP", "season_minutes"),
    "level": ("college",),
    "roster": ROSTER_FEATURES,
    "scoring": ("scoring.volume", "scoring.efficiency", "PTS36", "3PM36", "true_shooting"),
    "shooting": SHOOTING_FEATURES,
    "playmaking": ("playmaking.assists", "AST36"),
    "ball_security": ("ball_security", "TOV36"),
    "rebounding": ("rebounding.offensive", "rebounding.defensive", "TRB36", "OREB36", "DREB36"),
    "defense": ("defense.blocks", "defense.steals", "defense.fouls", "STL36", "BLK36", "PF36"),
}
BLEND_WEIGHTS = {"ridge": 1 / 3, "booster": 1 / 3, "svr": 1 / 3}
TOP_CORRECTION_FEATURES = (
    "ft_pct", "fg3a_rate", "fg3_pct", "AST36", "TOV36", "OREB36", "true_shooting", "bmi", "PF36", "STL36",
    "age", "BLK36", "DREB36", "PTS36", "MIN", "drafted_teammates", "height_in",
)
TOP_CORRECTION_QUANTILE = 0.8
TOP_CORRECTION_ALPHA = 30.0
SVR_C = 0.1
MAX_POINTS_PER_36 = 45.0
FREE_THROW_PRIOR = (0.72, 30.0)
THREE_POINT_PRIOR = (0.33, 40.0)
RIDGE_ALPHAS = np.logspace(-2, 3, 20)
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def name_key(name: Any) -> str:
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return "".join(w for w in re.sub(r"[^a-z ]", "", plain.replace("-", " ")).split() if w not in NAME_SUFFIXES)


def _number(value: Any) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return np.nan


def season_row(raw: dict[str, Any], season: dict[str, Any]) -> dict[str, Any] | None:
    if not season or season.get("TOV") is None:
        return None
    row = {
        "player_name": raw["player_name"],
        "draft_year": int(raw["draft_year"]),
        "pick": raw.get("draft_position") if raw.get("draft_position") not in ("", None) else None,
        "height": raw.get("height") or "",
        "weight": _number(raw.get("weight")),
        "age": _number(season.get("Age")),
        "college": bool(season.get("School")),
        "season": str(season.get("Season") or season.get("Year") or ""),
        "school": season.get("School") or None,
    }
    row.update({column: _number(season.get(column)) for column in BOX_COLUMNS})
    return row


def historical_rows(historical_dir: Path = HISTORICAL_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(historical_dir.glob("draft_class_*_raw.json")):
        for raw in json.loads(path.read_text()):
            cache = historical_dir / "players" / f"{raw['profile_link'].split('/')[-1]}.json"
            season = json.loads(cache.read_text()) if cache.exists() else {}
            row = season_row(raw, season)
            if row is not None:
                rows.append(row)
    return pd.DataFrame(rows)


def _per36(values: pd.Series, minutes: pd.Series) -> pd.Series:
    return values * 36.0 / minutes.where(minutes > 0)


def _rebound_split(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    total = frame.TRB.fillna(frame.OFF.fillna(0.0) + frame.DEF.fillna(0.0))
    measured = frame.OFF.notna() & frame.DEF.notna() & (total > 0)
    share = (frame.OFF / total).where(measured)
    offensive = total * share.fillna(share.median())
    return offensive, total - offensive


def add_ledger(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in BOX_COLUMNS:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    implausible = out.PTS * 36.0 > MAX_POINTS_PER_36 * out.MIN
    out.loc[implausible, "MIN"] = out.draft_year.map(out.MIN.groupby(out.draft_year).median())[implausible]
    minutes = out.MIN
    out["OREB"], out["DREB"] = _rebound_split(out)
    years = out.draft_year
    possessions = out.FGA + FREE_THROW_TRIP * out.FTA + out.TOV - out.OREB
    ppp = years.map(out.PTS.groupby(years).sum() / possessions.groupby(years).sum())
    shots = out.FGA + FREE_THROW_TRIP * out.FTA
    usage = _per36(shots + out.TOV, minutes)
    class_usage = years.map(usage.groupby(years).mean())
    break_even = ppp - USAGE_EFFICIENCY_RELIEF * (usage - class_usage)
    true_shooting = out.PTS / (2.0 * shots.where(shots > 0))
    class_true_shooting = years.map(out.PTS.groupby(years).sum() / (2.0 * shots.groupby(years).sum()))
    parts = {
        ("scoring", "volume"): ((ppp - break_even) * shots, usage, class_usage),
        ("scoring", "efficiency"): (out.PTS - ppp * shots, true_shooting, class_true_shooting),
        ("playmaking", "assists"): (ppp * POSSESSION_CREDIT["AST"] * out.AST, _per36(out.AST, minutes), None),
        ("rebounding", "offensive"): (ppp * POSSESSION_CREDIT["OREB"] * out.OREB, _per36(out.OREB, minutes), None),
        ("rebounding", "defensive"): (ppp * POSSESSION_CREDIT["DREB"] * out.DREB, _per36(out.DREB, minutes), None),
        ("defense", "blocks"): (ppp * POSSESSION_CREDIT["BLK"] * out.BLK, _per36(out.BLK, minutes), None),
        ("defense", "steals"): (ppp * POSSESSION_CREDIT["STL"] * out.STL, _per36(out.STL, minutes), None),
        ("defense", "fouls"): (ppp * POSSESSION_CREDIT["PF"] * out.PF, _per36(out.PF, minutes), None),
    }
    for (skill, part), (value, rate, league) in parts.items():
        out[f"{skill}.{part}"] = _per36(value, minutes)
        out[f"rate:{skill}.{part}"] = rate
        out[f"league:{skill}.{part}"] = league if league is not None else np.nan
    out["ball_security"] = _per36(-ppp * out.TOV, minutes)
    for skill, names in SKILL_PARTS.items():
        out[skill] = sum(out[f"{skill}.{part}"] for part in names)
    out["per36"] = sum(out[name] for name in COMPONENTS)
    out["usage"] = usage
    out["height_in"] = out.height.map(height_to_inches).replace(0, np.nan)
    out["height_group"] = out.height.map(lambda h: height_bucket(h) if height_to_inches(h) > 0 else None)
    out["season_minutes"] = (out.MIN * out.GP).fillna(0.0)
    return out


def _percentiles(values: np.ndarray, pool: np.ndarray) -> np.ndarray:
    pool = np.sort(pool[np.isfinite(pool)])
    if not pool.size:
        return np.full(values.shape, np.nan)
    below = np.searchsorted(pool, values, side="left")
    through = np.searchsorted(pool, values, side="right")
    return np.where(np.isfinite(values), 100.0 * (below + through) / (2.0 * pool.size), np.nan)


def _stabilized(values: pd.Series, minutes: pd.Series) -> pd.Series:
    prior = float(values.mean())
    return (minutes * values + RANK_PRIOR_MINUTES * prior) / (minutes + RANK_PRIOR_MINUTES)


def rank_targets() -> list[str]:
    return ["per36", *RANKED_COMPONENTS, *(f"{skill}.{part}" for skill, parts in SKILL_PARTS.items() for part in parts)]


def add_ranks(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    minutes = out.season_minutes
    for target in rank_targets():
        stable = _stabilized(out[target], minutes).to_numpy()
        league = target if target != "per36" else "total"
        out[f"rank:league:{league}"] = _percentiles(stable, stable)
        out[f"rank:height:{league}"] = np.nan
        for group, index in out.groupby("height_group").groups.items():
            values = stable[out.index.get_indexer(index)]
            out.loc[index, f"rank:height:{league}"] = _percentiles(values, values)
    return out


def career_floor_level(timelines: dict[str, list[dict[str, Any]]]) -> float:
    seasons = [point["pva_per36"] for points in timelines.values() for point in points if point["minutes"] >= FLOOR_SEASON_MINUTES]
    return float(np.quantile(seasons, FLOOR_QUANTILE))


def nba_careers_by_name(season_features: pd.DataFrame) -> dict[str, list[tuple[int, int]]]:
    firsts = season_features.assign(start=season_features["SEASON"].astype(str).str[:4].astype(int)).groupby("PLAYER_ID").agg(
        name=("PLAYER_NAME", "last"), start=("start", "min")
    )
    out: dict[str, list[tuple[int, int]]] = {}
    for player_id, row in firsts.iterrows():
        out.setdefault(name_key(row["name"]), []).append((int(player_id), int(row["start"])))
    return out


def nba_draft_slots(season_features: pd.DataFrame) -> dict[tuple[int, int], list[tuple[int, str]]]:
    if not {"DRAFT_YEAR", "DRAFT_NUMBER"} <= set(season_features.columns):
        return {}
    players = season_features.groupby("PLAYER_ID").agg(name=("PLAYER_NAME", "last"), year=("DRAFT_YEAR", "last"), pick=("DRAFT_NUMBER", "last"))
    players["year"] = pd.to_numeric(players["year"], errors="coerce")
    players["pick"] = pd.to_numeric(players["pick"], errors="coerce")
    out: dict[tuple[int, int], list[tuple[int, str]]] = {}
    for player_id, row in players.dropna(subset=["year", "pick"]).iterrows():
        out.setdefault((int(row["year"]), int(row["pick"])), []).append((int(player_id), name_key(row["name"])))
    return out


def match_by_slot(slots: dict[tuple[int, int], list[tuple[int, str]]], name: str, draft_year: int, pick: Any) -> int | None:
    number = pd.to_numeric(pick, errors="coerce")
    if pd.isna(number):
        return None
    candidates = slots.get((int(draft_year), int(number)), [])
    if len(candidates) == 1:
        return candidates[0][0]
    named = [pid for pid, key in candidates if key == name_key(name)]
    return named[0] if len(named) == 1 else None


def match_nba_player(careers: dict[str, list[tuple[int, int]]], name: str, draft_year: int) -> int | None:
    candidates = [pid for pid, start in careers.get(name_key(name), []) if draft_year - 1 <= start <= draft_year + 3]
    return candidates[0] if len(candidates) == 1 else None


def career_outcome(points: list[dict[str, Any]], floor: float, draft_year: int, seasons: int | None = None) -> tuple[float, float]:
    window = [p for p in points if int(p["season"][:4]) >= draft_year and (seasons is None or int(p["season"][:4]) < draft_year + seasons)]
    minutes = sum(p["minutes"] for p in window)
    value = sum(max(0.0, p["pva_per36"] - floor) * p["minutes"] / 36.0 for p in window)
    return float(minutes), float(value)


def add_outcomes(
    frame: pd.DataFrame,
    careers: dict[str, list[tuple[int, int]]],
    timelines: dict[str, list[dict[str, Any]]],
    slots: dict[tuple[int, int], list[tuple[int, str]]] | None = None,
) -> pd.DataFrame:
    out = frame.copy()
    floor = career_floor_level(timelines)
    ids, early, career = [], [], []
    for name, year, pick in zip(out.player_name, out.draft_year, out.pick):
        player_id = match_by_slot(slots or {}, name, int(year), pick) or match_nba_player(careers, name, int(year))
        points = timelines.get(str(player_id), []) if player_id else []
        ids.append(player_id)
        early.append(career_outcome(points, floor, int(year), OUTCOME_SEASONS))
        career.append(career_outcome(points, floor, int(year)))
    out["nba_player_id"] = ids
    out["early_minutes"] = [minutes for minutes, _ in early]
    out["early_value"] = [value for _, value in early]
    out["career_minutes"] = [minutes for minutes, _ in career]
    out["career_value"] = [value for _, value in career]
    out["rotation_career"] = (out.early_minutes >= ROTATION_CAREER_MINUTES).astype(int)
    return out


def _shrunk_rate(made: pd.Series, attempts: pd.Series, prior: tuple[float, float]) -> pd.Series:
    mean, weight = prior
    return (made.fillna(0.0) + mean * weight) / (attempts.fillna(0.0) + weight)


def class_teammates(frame: pd.DataFrame) -> pd.Series:
    school = frame.school.where(frame.college.astype(bool))
    same_school = frame.groupby([frame.draft_year, school]).player_name.transform("size") - 1
    return same_school.reindex(frame.index).where(school.notna(), 0.0).fillna(0.0)


def add_projection_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["class_teammates"] = class_teammates(out)
    class_size = out.groupby("draft_year").player_name.transform("size")
    out["drafted_teammates"] = out.class_teammates * DRAFT_SLOTS / class_size.clip(lower=DRAFT_SLOTS)
    out["minutes_x_teammates"] = out.MIN * out.drafted_teammates
    games = out.GP.fillna(0.0)
    out["ft_pct"] = _shrunk_rate(out.FTM * games, out.FTA * games, FREE_THROW_PRIOR)
    out["fg3_pct"] = _shrunk_rate(out["3PM"] * games, out["3PA"] * games, THREE_POINT_PRIOR)
    out["fg3a_rate"] = out["3PA"] / out.FGA.where(out.FGA > 0)
    out["fta_rate"] = out.FTA / out.FGA.where(out.FGA > 0)
    out["true_shooting"] = out.PTS / (2.0 * (out.FGA + FREE_THROW_TRIP * out.FTA)).where(out.FGA > 0)
    for column in ("PTS", "3PM", "AST", "TRB", "OREB", "DREB", "STL", "BLK", "PF", "TOV"):
        out[f"{column}36"] = _per36(out[column], out.MIN)
    out["age_squared"] = (out.age - 20.0) ** 2
    out["age_x_production"] = (out.age - 20.0) * out.per36
    out["bmi"] = 703.0 * out.weight / out.height_in.where(out.height_in > 0) ** 2
    return out


def _design(frame: pd.DataFrame, medians: pd.Series, features: tuple[str, ...]) -> pd.DataFrame:
    return frame[list(features)].astype(float).fillna(medians[list(features)])


def _regressor() -> Any:
    return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))


def _booster() -> Any:
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.02, max_leaf_nodes=6, min_samples_leaf=30, l2_regularization=2.0, random_state=0)


def _svr() -> Any:
    return make_pipeline(StandardScaler(), SVR(C=SVR_C, epsilon=0.1, gamma="scale"))


def _classifier() -> Any:
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=10, max_iter=2000))


def _ridge_contributions(model: Any, design: pd.DataFrame) -> pd.DataFrame:
    scaler, ridge = model[0], model[-1]
    standardized = (design.to_numpy() - scaler.mean_) / scaler.scale_
    effects = pd.DataFrame(standardized * ridge.coef_ * 100.0, index=design.index, columns=list(PROJECTION_FEATURES))
    return _grouped(effects)


def _occlusion_contributions(model: Any, design: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    base = model.predict(design)
    out = {}
    for group, columns in DRIVER_GROUPS.items():
        present = [column for column in columns if column in design.columns]
        neutral = design.copy()
        neutral[present] = medians[present].to_numpy()
        out[group] = (base - model.predict(neutral)) * 100.0
    return pd.DataFrame(out, index=design.index)


def _grouped(effects: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({group: effects[[c for c in columns if c in effects.columns]].sum(axis=1) for group, columns in DRIVER_GROUPS.items()})


class Blend:
    def __init__(self, rows: pd.DataFrame, target: pd.Series, medians: pd.Series):
        self.medians = medians
        self.ridge = _regressor().fit(_design(rows, medians, PROJECTION_FEATURES), target)
        self.booster = _booster().fit(_design(rows, medians, BOOSTED_FEATURES), target)
        self.svr = _svr().fit(_design(rows, medians, PROJECTION_FEATURES), target)

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        design = _design(rows, self.medians, PROJECTION_FEATURES)
        return (
            BLEND_WEIGHTS["ridge"] * self.ridge.predict(design)
            + BLEND_WEIGHTS["booster"] * self.booster.predict(_design(rows, self.medians, BOOSTED_FEATURES))
            + BLEND_WEIGHTS["svr"] * self.svr.predict(design)
        )

    def drivers(self, rows: pd.DataFrame) -> pd.DataFrame:
        design = _design(rows, self.medians, PROJECTION_FEATURES)
        return (
            BLEND_WEIGHTS["ridge"] * _ridge_contributions(self.ridge, design)
            + BLEND_WEIGHTS["booster"] * _occlusion_contributions(self.booster, _design(rows, self.medians, BOOSTED_FEATURES), self.medians)
            + BLEND_WEIGHTS["svr"] * _occlusion_contributions(self.svr, design, self.medians)
        )


def _held_out_class_scores(rows: pd.DataFrame, target: pd.Series, medians: pd.Series, year: int) -> pd.Series:
    held = rows.draft_year == year
    return pd.Series(Blend(rows[~held], target[~held], medians).score(rows[held]), index=rows.index[held])


def out_of_class_scores(rows: pd.DataFrame, target: pd.Series, medians: pd.Series) -> pd.Series:
    parts = Parallel(n_jobs=-1)(
        delayed(_held_out_class_scores)(rows, target, medians, year) for year in sorted(rows.draft_year.unique())
    )
    return pd.concat(parts).reindex(rows.index)


class TopCorrection:
    def __init__(self, rows: pd.DataFrame, target: pd.Series, base_scores: pd.Series, medians: pd.Series):
        self.medians = medians
        self.threshold = float(np.quantile(base_scores, TOP_CORRECTION_QUANTILE))
        top = base_scores >= self.threshold
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=TOP_CORRECTION_ALPHA)).fit(
            _design(rows[top], medians, TOP_CORRECTION_FEATURES), (target - base_scores)[top]
        )

    def _gate(self, base_scores: np.ndarray) -> np.ndarray:
        return (np.asarray(base_scores) >= self.threshold).astype(float)

    def adjust(self, rows: pd.DataFrame, base_scores: np.ndarray) -> np.ndarray:
        return self._gate(base_scores) * self.model.predict(_design(rows, self.medians, TOP_CORRECTION_FEATURES))

    def drivers(self, rows: pd.DataFrame, base_scores: np.ndarray) -> pd.DataFrame:
        scaler, ridge = self.model[0], self.model[-1]
        design = _design(rows, self.medians, TOP_CORRECTION_FEATURES)
        standardized = (design.to_numpy() - scaler.mean_) / scaler.scale_
        effects = pd.DataFrame(standardized * ridge.coef_ * 100.0, index=rows.index, columns=list(TOP_CORRECTION_FEATURES))
        return _grouped(effects).mul(self._gate(base_scores), axis=0)


class Projection:
    def __init__(self, rows: pd.DataFrame, target: pd.Series, medians: pd.Series):
        self.medians = medians
        self.blend = Blend(rows, target, medians)
        self.correction = TopCorrection(rows, target, out_of_class_scores(rows, target, medians), medians)
        self.classifier = _classifier().fit(_design(rows, medians, PROJECTION_FEATURES), rows.rotation_career)

    def score(self, rows: pd.DataFrame) -> np.ndarray:
        base = self.blend.score(rows)
        return base + self.correction.adjust(rows, base)

    def chance(self, rows: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(_design(rows, self.medians, PROJECTION_FEATURES))[:, 1]

    def drivers(self, rows: pd.DataFrame) -> pd.DataFrame:
        return self.blend.drivers(rows) + self.correction.drivers(rows, self.blend.score(rows))


def class_rank(values: pd.Series, classes: pd.Series) -> pd.Series:
    return values.groupby(classes).rank(pct=True)


def fit_projection(frame: pd.DataFrame, last_training_class: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    training = frame[(frame.draft_year <= last_training_class) & frame.pick.notna() & ~frame.current]
    target = class_rank(training.career_value, training.draft_year)
    medians = training[list(dict.fromkeys(BOOSTED_FEATURES + TOP_CORRECTION_FEATURES))].astype(float).median()
    scores = pd.Series(np.nan, index=frame.index)
    chances = pd.Series(np.nan, index=frame.index)
    drivers = pd.DataFrame(np.nan, index=frame.index, columns=list(DRIVER_GROUPS))
    out_of_sample = pd.Series(False, index=frame.index)

    def apply(model: Projection, rows: pd.Index) -> None:
        subset = frame.loc[rows]
        scores.loc[rows] = model.score(subset)
        chances.loc[rows] = model.chance(subset)
        drivers.loc[rows] = model.drivers(subset).to_numpy()

    for year in sorted(training.draft_year.unique()):
        held_out = frame.index[(frame.draft_year == year) & ~frame.current]
        fold = training[training.draft_year != year]
        apply(Projection(fold, target.loc[fold.index], medians), held_out)
        out_of_sample.loc[held_out] = True
    full = Projection(training, target, medians)
    apply(full, frame.index[~out_of_sample])

    reference = np.sort(scores.loc[training.index].to_numpy())
    percentile = pd.Series(100.0 * np.searchsorted(reference, scores.to_numpy(), side="right") / reference.size, index=frame.index)
    projection = pd.DataFrame({
        "projection_score": scores,
        "projection_percentile": percentile.clip(0.5, 99.5),
        "rotation_chance": chances,
        "projection_out_of_sample": out_of_sample,
    }).join(drivers.add_prefix("driver:"))
    meta = {
        "target": "career",
        "training_classes": [int(training.draft_year.min()), int(training.draft_year.max())],
        "training_prospects": int(len(training)),
        "rotation_rate": round(float(training.rotation_career.mean()), 3),
        "alpha": float(full.blend.ridge[-1].alpha_),
        "blend_weights": {name: round(weight, 3) for name, weight in BLEND_WEIGHTS.items()},
        "top_correction": {"quantile": TOP_CORRECTION_QUANTILE, "alpha": TOP_CORRECTION_ALPHA, "features": list(TOP_CORRECTION_FEATURES)},
        "validation": _validation(training, scores.loc[training.index], chances.loc[training.index], target),
        "medians": {k: round(float(v), 4) for k, v in medians.items()},
    }
    return projection, meta


def _validation(training: pd.DataFrame, scores: pd.Series, chances: pd.Series, target: pd.Series) -> dict[str, float]:
    ranked = training.assign(score=scores)
    top_ten = ranked.groupby("draft_year").apply(lambda cls: cls.nlargest(10, "score").rotation_career.mean()).mean()
    within = ranked.groupby("draft_year").apply(lambda cls: spearmanr(cls.score, cls.career_value)[0]).mean()
    top_five = ranked.assign(career=target).groupby("draft_year").apply(lambda cls: cls.nlargest(5, "score").career.mean()).mean()
    return {
        "spearman": round(float(spearmanr(scores, target)[0]), 3),
        "within_class_spearman": round(float(within), 3),
        "top10_rotation_rate": round(float(top_ten), 3),
        "top5_career_percentile": round(float(top_five) * 100.0, 1),
        "rotation_auc": round(float(roc_auc_score(training.rotation_career, chances)), 3),
        "draft_pick_spearman": round(float(spearmanr(-training.pick.astype(float), target)[0]), 3),
    }


def _round(value: Any, digits: int = 2) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def _rank_scope(row: pd.Series, scope: str) -> dict[str, int]:
    out = {}
    for column, value in row.items():
        prefix = f"rank:{scope}:"
        if isinstance(column, str) and column.startswith(prefix) and pd.notna(value):
            out[column[len(prefix):]] = int(round(min(max(float(value), 1.0), 99.0)))
    return out


def generated_value_payload(row: pd.Series, height_pools: dict[str, int]) -> dict[str, Any]:
    breakdown = {
        skill: [
            {
                "key": part,
                "value": _round(row[f"{skill}.{part}"]),
                "rate": _round(row[f"rate:{skill}.{part}"], 3),
                "league": _round(row[f"league:{skill}.{part}"], 3),
            }
            for part in parts
        ]
        for skill, parts in SKILL_PARTS.items()
    }
    league = _rank_scope(row, "league")
    return {
        "per36": _round(row.per36),
        "percentile": league.get("total"),
        "components": {name: _round(row[name]) for name in COMPONENTS},
        "skill_ranks": {skill: league.get(skill) for skill in SKILL_PARTS},
        "breakdown": breakdown,
        "ranks": {"league": league, "height": _rank_scope(row, "height")},
        "height_group": row.height_group,
        "height_pool": height_pools.get(row.height_group),
        "minutes_per_game": _round(row.MIN, 1),
        "games": int(row.GP) if pd.notna(row.GP) else None,
        "pool_label": "Prospects",
        "average_label": "class",
    }


def projection_payload(row: pd.Series) -> dict[str, Any]:
    drivers = [
        {"key": group, "effect": _round(row[f"driver:{group}"], 1)}
        for group in DRIVER_GROUPS
        if pd.notna(row[f"driver:{group}"])
    ]
    return {
        "percentile": _round(row.projection_percentile, 1),
        "rotation_chance": _round(row.rotation_chance, 3),
        "out_of_sample": bool(row.projection_out_of_sample),
        "drivers": sorted(drivers, key=lambda d: -abs(d["effect"])),
        "inputs": {
            "age": _round(row.age, 1),
            "height": row.height or None,
            "weight": _round(row.weight, 0),
            "minutes_per_game": _round(row.MIN, 1),
            "games": int(row.GP) if pd.notna(row.GP) else None,
            "college": bool(row.college),
            "season": row.season or None,
            "school": row.school if isinstance(row.school, str) else None,
            "class_teammates": int(row.class_teammates),
            "free_throw_pct": _round(row.FTM / row.FTA, 3) if row.FTA and row.FTA > 0 else None,
            "three_pct": _round(row["3PM"] / row["3PA"], 3) if row["3PA"] and row["3PA"] > 0 else None,
            "three_rate": _round(row.fg3a_rate, 3),
        },
    }


def outcome_payload(row: pd.Series) -> dict[str, Any] | None:
    if row.current or pd.isna(row.get("early_minutes")):
        return None
    return {
        "early_minutes": int(row.early_minutes),
        "early_value": _round(row.early_value, 1),
        "career_minutes": int(row.career_minutes),
        "career_value": _round(row.career_value, 1),
        "seasons": OUTCOME_SEASONS,
    }


def value_map(frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for year, rows in frame.groupby("draft_year"):
        out[str(int(year))] = [
            {
                "id": row.prospect_id,
                "name": row.player_name,
                "per36": _round(row.per36),
                **{name: _round(getattr(row, name)) for name in COMPONENTS},
                "group": row.height_group,
            }
            for row in rows.itertuples()
            if pd.notna(row.per36)
        ]
    return out


def build_prospect_model(
    rows: pd.DataFrame,
    *,
    season_features: pd.DataFrame,
    timelines: dict[str, list[dict[str, Any]]],
    last_training_class: int,
) -> dict[str, Any]:
    frame = add_projection_features(add_ranks(add_ledger(rows))).reset_index(drop=True)
    frame = add_outcomes(frame, nba_careers_by_name(season_features), timelines, nba_draft_slots(season_features))
    projection, meta = fit_projection(frame, last_training_class)
    frame = frame.join(projection)
    height_pools = frame.height_group.value_counts().to_dict()
    prospects = {}
    for _, row in frame.iterrows():
        prospects[prospect_key(row.draft_year, row.prospect_id)] = {
            "generated_value": generated_value_payload(row, height_pools),
            "projection": projection_payload(row),
            "outcome": outcome_payload(row),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pool": {"prospects": int(len(frame)), "classes": [int(frame.draft_year.min()), int(frame.draft_year.max())]},
        "projection": meta,
        "prospects": prospects,
        "value_maps": value_map(frame),
    }


def prospect_key(draft_year: Any, prospect_id: Any) -> str:
    return f"{int(draft_year)}|{prospect_id}"


def write_prospect_model(model: dict[str, Any], path: Path = PROSPECT_MODEL_PATH) -> None:
    path.write_bytes(gzip.compress(json.dumps(model, separators=(",", ":")).encode(), mtime=0))


def load_prospect_model(path: Path = PROSPECT_MODEL_PATH) -> dict[str, Any] | None:
    return json.loads(gzip.decompress(path.read_bytes())) if path.exists() else None


def prospect_model_fields(model: dict[str, Any] | None, draft_year: Any, prospect_id: Any) -> dict[str, Any]:
    if not model or draft_year is None:
        return {}
    return dict(model["prospects"].get(prospect_key(draft_year, prospect_id)) or {})


def _projection_percentile(model: dict[str, Any] | None, draft_year: Any, prospect_id: Any, by_id: dict[str, list[float]]) -> float | None:
    exact = prospect_model_fields(model, draft_year, prospect_id).get("projection", {}).get("percentile")
    if exact is not None:
        return exact
    matches = by_id.get(str(prospect_id), [])
    return matches[0] if len(matches) == 1 else None


def projection_quality(model: dict[str, Any] | None, draft_year: Any, prospect_ids: Any) -> np.ndarray:
    by_id: dict[str, list[float]] = {}
    for key, fields in (model or {}).get("prospects", {}).items():
        by_id.setdefault(key.split("|", 1)[1], []).append(fields["projection"]["percentile"])
    percentiles = [_projection_percentile(model, draft_year, pid, by_id) for pid in prospect_ids]
    values = np.array([np.nan if value is None else value / 100.0 for value in percentiles], dtype=float)
    return np.where(np.isfinite(values), values, 0.5)


@lru_cache(maxsize=1)
def career_value_percentiles() -> dict[int, float]:
    from analytics.player_profiles.player_indexes import load_player_indexes, rebuild_player_indexes

    careers = (load_player_indexes() or rebuild_player_indexes())["winning_value"]["careers"]
    return {int(pid): career["possession_value"]["percentile"] / 100.0 for pid, career in careers.items() if career.get("possession_value")}


def nba_value_quality(player_ids: Any) -> np.ndarray:
    lookup = career_value_percentiles()
    values = np.array([lookup.get(int(pid), np.nan) for pid in player_ids], dtype=float)
    return np.where(np.isfinite(values), values, np.nanmedian(values) if np.isfinite(values).any() else 0.5)
