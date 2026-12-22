from __future__ import annotations

import json
import logging

import pandas as pd

from analytics.draft_year import normalize_prospects_payload
from analytics.player_profiles.player_indexes import load_player_indexes, read_season_features, rebuild_player_indexes
from analytics.prospect_model import (
    HISTORICAL_DIR,
    OUTCOME_SEASONS,
    PROSPECT_MODEL_PATH,
    career_value_percentiles,
    build_prospect_model,
    historical_rows,
    name_key,
    season_row,
    write_prospect_model,
)
from config import DATA_STATIC_DIR, PROSPECTS_JSON_PATH
from pipelines.historical_prospects_pipeline import HistoricalProspectsPipeline
from pipelines.prospects_pipeline import DEFAULT_SOURCE_URL, fetch_html, scrape_prospect_stats

logger = logging.getLogger(__name__)


def current_class() -> tuple[int, list[dict]]:
    payload = json.loads(PROSPECTS_JSON_PATH.read_text())
    records, meta = normalize_prospects_payload(payload)
    return int(meta["draft_class_year"]), records


def current_links(year: int, records: list[dict], refresh: bool) -> dict[str, str]:
    path = HISTORICAL_DIR / f"current_class_{year}_links.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    table = scrape_prospect_stats(fetch_html(DEFAULT_SOURCE_URL))
    by_name = {name_key(player): link for player, link in zip(table["Player"], table["profile_link"]) if link}
    links = {record["prospect_id"]: by_name[name_key(record["player_name"])] for record in records if name_key(record["player_name"]) in by_name}
    path.write_text(json.dumps(links, indent=1))
    return links


def current_rows(refresh: bool) -> pd.DataFrame:
    year, records = current_class()
    links = current_links(year, records, refresh)
    fetcher = HistoricalProspectsPipeline()
    rows = []
    for record in records:
        link = links.get(record["prospect_id"])
        season = fetcher.fetch_player_pre_draft_stats(link, year, force=refresh) if link else None
        raw = {"player_name": record["player_name"], "draft_year": year, "height": record.get("height"), "weight": record.get("weight")}
        row = season_row(raw, season or {})
        if row is not None:
            rows.append({**row, "prospect_id": record["prospect_id"], "current": True})
    logger.info("Current class %d: %d of %d prospects with a season row", year, len(rows), len(records))
    return pd.DataFrame(rows)


def historical_ids() -> dict[tuple[str, int], str]:
    ids = {}
    for path in sorted((DATA_STATIC_DIR / "draft").glob("prospects_*.json")):
        year = int(path.stem.split("_")[-1])
        records, _ = normalize_prospects_payload(json.loads(path.read_text()))
        ids.update({(record["player_name"], year): record["prospect_id"] for record in records})
    return ids


def all_rows(refresh_current: bool) -> pd.DataFrame:
    history = historical_rows()
    ids = historical_ids()
    history["prospect_id"] = [ids.get((name, int(year))) for name, year in zip(history.player_name, history.draft_year)]
    history = history[history.prospect_id.notna()].assign(current=False)
    return pd.concat([history, current_rows(refresh_current)], ignore_index=True)


def rebuild_prospect_model(*, refresh_current: bool = False, last_training_class: int | None = None) -> dict:
    indexes = load_player_indexes() or rebuild_player_indexes()
    season_features = read_season_features()
    latest_start = int(season_features["SEASON"].astype(str).str[:4].astype(int).max())
    model = build_prospect_model(
        all_rows(refresh_current),
        season_features=season_features,
        timelines=indexes["winning_value"]["timelines"],
        last_training_class=last_training_class or latest_start - OUTCOME_SEASONS + 1,
    )
    write_prospect_model(model)
    career_value_percentiles.cache_clear()
    logger.info("Wrote %s: %d prospects, validation %s", PROSPECT_MODEL_PATH.name, len(model["prospects"]), json.dumps(model["projection"]["validation"]))
    return model
