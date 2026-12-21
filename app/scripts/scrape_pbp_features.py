from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashplayershotlocations,
    leaguedashplayerstats,
    leaguedashptdefend,
    leaguedashptstats,
    leaguedashteamstats,
    leaguehustlestatsplayer,
    synergyplaytypes,
    teamplayeronoffsummary,
)

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from analytics.player_profiles.nba_client import NbaStatsClient

logger = logging.getLogger("scrape_pbp_features")

RAW_DIR = APP_ROOT / "data" / "pbp" / "raw"
FIRST_PBP_SEASON = 1996
FIRST_ONOFF_SEASON = 2005
FIRST_TRACKING_SEASON = 2013
FIRST_PLAYTYPE_SEASON = 2015
TRACKING_MEASURES = ["Drives", "Passing", "CatchShoot", "PullUpShot", "Possessions"]
PLAY_TYPES = ["Isolation", "PRBallHandler", "PRRollman", "Postup", "Spotup", "Handoff", "Cut", "OffScreen", "Transition", "OffRebound"]


def season_label(start: int) -> str:
    return f"{start}-{str(start + 1)[-2:]}"


def flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = [f"{zone} {stat}".strip() for zone, stat in frame.columns]
    return frame


def league_jobs(season: str, start: int) -> list[tuple[str, callable]]:
    timeout = 60
    jobs = [
        ("scoring", lambda: leaguedashplayerstats.LeagueDashPlayerStats(season=season, measure_type_detailed_defense="Scoring", per_mode_detailed="Totals", timeout=timeout)),
        ("advanced", lambda: leaguedashplayerstats.LeagueDashPlayerStats(season=season, measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", timeout=timeout)),
        ("team_advanced", lambda: leaguedashteamstats.LeagueDashTeamStats(season=season, measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", timeout=timeout)),
        ("team_four_factors", lambda: leaguedashteamstats.LeagueDashTeamStats(season=season, measure_type_detailed_defense="Four Factors", per_mode_detailed="Totals", timeout=timeout)),
        ("shot_zones", lambda: leaguedashplayershotlocations.LeagueDashPlayerShotLocations(season=season, distance_range="By Zone", per_mode_detailed="Totals", timeout=timeout)),
    ]
    if start >= FIRST_TRACKING_SEASON:
        for measure in TRACKING_MEASURES:
            jobs.append((f"tracking_{measure.lower()}", lambda m=measure: leaguedashptstats.LeagueDashPtStats(season=season, pt_measure_type=m, player_or_team="Player", per_mode_simple="Totals", timeout=timeout)))
        jobs.append(("rim_defense", lambda: leaguedashptdefend.LeagueDashPtDefend(season=season, defense_category="Less Than 6Ft", per_mode_simple="Totals", timeout=timeout)))
    if start >= FIRST_PLAYTYPE_SEASON:
        jobs.append(("hustle", lambda: leaguehustlestatsplayer.LeagueHustleStatsPlayer(season=season, per_mode_time="Totals", timeout=timeout)))
        for play_type in PLAY_TYPES:
            jobs.append((f"playtype_{play_type.lower()}", lambda p=play_type: synergyplaytypes.SynergyPlayTypes(season=season, play_type_nullable=p, player_or_team_abbreviation="P", type_grouping_nullable="offensive", per_mode_simple="Totals", timeout=timeout)))
    return jobs


def onoff_jobs(season: str, team_ids: list[int]) -> list[tuple[str, callable]]:
    return [
        (
            f"onoff_{team_id}",
            lambda t=team_id: teamplayeronoffsummary.TeamPlayerOnOffSummary(team_id=t, season=season, measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", timeout=60),
        )
        for team_id in team_ids
    ]


def run_jobs(client: NbaStatsClient, season: str, jobs: list[tuple[str, callable]], refresh: bool) -> None:
    season_dir = RAW_DIR / season
    season_dir.mkdir(parents=True, exist_ok=True)
    for name, factory in jobs:
        target = season_dir / f"{name}.parquet"
        if target.exists() and not refresh:
            continue
        result = client.fetch(name, factory, {"season": season})
        frames = [flatten_columns(f) for f in result.frames.values()]
        if name.startswith("onoff_"):
            frame = pd.concat([frames[1], frames[2]], ignore_index=True)
        else:
            frame = frames[0]
        frame.to_parquet(target, index=False)
        logger.info("%s %s: %d rows", season, name, len(frame))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=FIRST_PBP_SEASON)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--skip-onoff", action="store_true")
    parser.add_argument("--refresh-season", type=int, action="append", default=[])
    parser.add_argument("--sleep", type=float, default=0.8)
    parser.add_argument("--retries", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    client = NbaStatsClient(timeout=60, retries=args.retries, base_sleep=args.sleep)
    for start in range(args.first, args.last + 1):
        season = season_label(start)
        refresh = start in args.refresh_season
        run_jobs(client, season, league_jobs(season, start), refresh)
        if not args.skip_onoff and start >= FIRST_ONOFF_SEASON:
            teams = pd.read_parquet(RAW_DIR / season / "team_advanced.parquet")
            run_jobs(client, season, onoff_jobs(season, teams["TEAM_ID"].astype(int).tolist()), refresh)


if __name__ == "__main__":
    main()
