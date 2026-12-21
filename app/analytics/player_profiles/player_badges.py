from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

EARN_PERCENTILE = 90.0
ELITE_TOP_SHARE = 3
MIN_RELIABILITY = 0.5


@dataclass(frozen=True)
class BadgeRule:
    id: str
    label: str
    category: str
    metric: str
    describe: Callable[[dict[str, dict[str, Any]]], str]
    lower_is_better: bool = False
    threshold: float = EARN_PERCENTILE
    requires: tuple[tuple[str, float], ...] = ()


def _value(metrics: dict[str, dict[str, Any]], key: str) -> float:
    return float(metrics[key]["value"])


def _pct(metrics: dict[str, dict[str, Any]], key: str) -> str:
    return f"{_value(metrics, key):.0f}%"


RULES: tuple[BadgeRule, ...] = (
    BadgeRule(
        "floor_spacer", "Floor spacer", "scoring", "three_volume",
        lambda m: f"{_value(m, 'three_volume'):.1f} made threes per 100 possessions",
    ),
    BadgeRule(
        "efficient_scorer", "Efficient scorer", "scoring", "relative_ts",
        lambda m: f"True shooting {_value(m, 'relative_ts'):+.1f} points above league average on {_pct(m, 'usage')} usage",
        requires=(("usage", 40.0),),
    ),
    BadgeRule(
        "shot_creator", "Shot creator", "scoring", "self_created",
        lambda m: f"{_pct(m, 'self_created')} of makes unassisted on {_pct(m, 'usage')} usage",
        threshold=85.0,
        requires=(("usage", 75.0),),
    ),
    BadgeRule(
        "rim_attacker", "Rim attacker", "scoring", "rim_rate",
        lambda m: f"{_pct(m, 'rim_rate')} of shots in the restricted area",
    ),
    BadgeRule(
        "foul_magnet", "Gets to the line", "scoring", "free_throw_rate",
        lambda m: f"{_value(m, 'free_throw_rate'):.2f} free throws per field-goal attempt",
    ),
    BadgeRule(
        "table_setter", "Table setter", "playmaking", "assist_rate",
        lambda m: f"Assisted {_pct(m, 'assist_rate')} of teammates' baskets while on the floor",
    ),
    BadgeRule(
        "connector", "Connector", "playmaking", "hockey_assists",
        lambda m: f"{_value(m, 'hockey_assists'):.1f} passes per 36 that set up an assist",
    ),
    BadgeRule(
        "sure_handed", "Sure-handed", "playmaking", "turnover_rate",
        lambda m: f"Turns it over on {_pct(m, 'turnover_rate')} of plays while using {_pct(m, 'usage')} of possessions",
        lower_is_better=True,
        threshold=85.0,
        requires=(("usage", 60.0),),
    ),
    BadgeRule(
        "rim_protector", "Rim protector", "defense", "rim_points_saved",
        lambda m: f"Saves {_value(m, 'rim_points_saved'):.1f} points per 36 on shots within six feet",
    ),
    BadgeRule(
        "shot_blocker", "Shot blocker", "defense", "block_rate",
        lambda m: f"{_value(m, 'block_rate'):.1f} blocks per 100 possessions",
    ),
    BadgeRule(
        "pickpocket", "Pickpocket", "defense", "steal_rate",
        lambda m: f"{_value(m, 'steal_rate'):.1f} steals per 100 possessions",
    ),
    BadgeRule(
        "disruptor", "Disruptor", "defense", "deflections",
        lambda m: f"{_value(m, 'deflections'):.1f} deflections per 36",
    ),
    BadgeRule(
        "charge_taker", "Takes charges", "defense", "charges",
        lambda m: f"{_value(m, 'charges') * 82 * 30 / 36:.0f} charges drawn per 82 games at 30 minutes",
    ),
    BadgeRule(
        "glass_cleaner", "Glass cleaner", "rebounding", "defensive_rebound_rate",
        lambda m: f"Grabs {_pct(m, 'defensive_rebound_rate')} of available defensive rebounds",
    ),
    BadgeRule(
        "second_chance", "Offensive rebounder", "rebounding", "offensive_rebound_rate",
        lambda m: f"Grabs {_pct(m, 'offensive_rebound_rate')} of available offensive rebounds",
    ),
)


def _standing(metric: dict[str, Any], lower_is_better: bool) -> float | None:
    percentile = metric.get("percentile")
    if percentile is None:
        return None
    return 100.0 - float(percentile) if lower_is_better else float(percentile)


def _settled(metric: dict[str, Any]) -> bool:
    return float(metric.get("reliability") or 0.0) >= MIN_RELIABILITY


def _meets_requirements(rule: BadgeRule, metrics: dict[str, dict[str, Any]]) -> bool:
    for key, minimum in rule.requires:
        metric = metrics.get(key)
        if metric is None or metric.get("percentile") is None or float(metric["percentile"]) < minimum:
            return False
    return True


def _badge(rule: BadgeRule, metrics: dict[str, dict[str, Any]], standing: float, pool: str) -> dict[str, Any]:
    top_share = max(1, round(100.0 - standing))
    return {
        "id": rule.id,
        "label": rule.label,
        "category": rule.category,
        "tier": "elite" if top_share <= ELITE_TOP_SHARE else "earned",
        "percentile": round(standing, 1),
        "detail": rule.describe(metrics),
        "rank_text": f"Top {top_share}% of {pool}",
    }


def player_badges(advanced_profile: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not advanced_profile:
        return []
    metrics = {metric["key"]: metric for metric in advanced_profile.get("metrics", [])}
    pool = "rotation players that season" if advanced_profile.get("scope") == "season" else "players with 3,000+ career minutes"
    badges = []
    for rule in RULES:
        metric = metrics.get(rule.metric)
        if metric is None or not _settled(metric):
            continue
        standing = _standing(metric, rule.lower_is_better)
        if standing is None or standing < rule.threshold or not _meets_requirements(rule, metrics):
            continue
        badges.append(_badge(rule, metrics, standing, pool))
    return sorted(badges, key=lambda badge: badge["percentile"], reverse=True)
