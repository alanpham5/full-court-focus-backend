import json
import threading

from fastapi import APIRouter, HTTPException, Query, Request

from config import (
    PLAYER_METADATA_PATH,
    PLAYER_PBP_FEATURES_PATH,
    PLAYER_PROFILES_PATH,
    PLAYER_SEASON_FEATURES_PATH,
)
from models.schemas import (
    PlayerLeaderItem,
    PlayerLeadersResponse,
    PlayerProfileResponse,
    PlayerSearchSuggestion,
    SimilarPlayer,
)
from analytics.player_profiles.archetypes import (
    calculate_adjusted_pfv,
    calculate_apfv,
    calculate_apfv_batch_by_height,
    calculate_pfv,
    height_bucket,
    remove_mpg_adjustment_from_metrics,
)
from analytics.player_profiles.season_profiles import (
    build_season_bundle,
    normalize_season,
)
from analytics.player_search import rank_player_search
from analytics.player_profiles.player_badges import player_badges
from analytics.player_profiles.season_similarity import build_season_pool, similar_player_seasons
from analytics.player_profiles.advanced_metrics import (
    advanced_profile_fields,
    build_advanced_index,
)
from analytics.player_profiles.winning_value import (
    build_winning_value_index,
    value_leaders,
    winning_value_fields,
)
from analytics.skill_ratings import SKILL_AXES, compute_skill_ratings
from analytics.player_profiles.features import height_to_inches

router = APIRouter(prefix="/players", tags=["players"])

PLAYSTYLE_METRIC_KEYS = (
    "pts_per36",
    "reb_per36",
    "ast_per36",
    "blk_per36",
    "stl_per36",
    "ts_pct",
    "tov_per36",
    "efg_pct",
    "ast_pct",
    "fg3a_rate",
    "fta_rate",
    "mpg",
)


@router.get("/search", response_model=list[PlayerSearchSuggestion])
def search_players(
    request: Request,
    q: str = Query(..., min_length=1),
    limit: int = Query(8, ge=1, le=25),
):
    metadata = getattr(request.app.state, "player_metadata", None)
    if metadata is None:
        if not PLAYER_METADATA_PATH.exists():
            return []
        with PLAYER_METADATA_PATH.open() as f:
            metadata = json.load(f)

    ranked = rank_player_search(q, metadata, limit, _profiles(request))
    active = _active_players(request)
    return [
        PlayerSearchSuggestion(
            player_id=int(pid),
            player_name=metadata[pid]["player_name"],
            role=str(metadata[pid].get("role", "")),
            career_span=str(metadata[pid].get("career_span", "")),
            archetypes=list(metadata[pid].get("archetypes", [])),
            current_season=active.get(int(pid)),
        )
        for pid, _score in ranked
    ]


def _active_players(request: Request) -> dict[int, str]:
    cached = getattr(request.app.state, "active_player_seasons", None)
    if cached is not None:
        return cached
    frame = _season_features(request)
    active: dict[int, str] = {}
    if not frame.empty and "SEASON" in frame.columns:
        latest = str(frame["SEASON"].astype(str).max())
        ids = frame.loc[frame["SEASON"].astype(str) == latest, "PLAYER_ID"]
        active = {int(pid): latest for pid in _numeric_ids(ids)}
    request.app.state.active_player_seasons = active
    return active


def _numeric_ids(values):
    import pandas as pd

    return pd.to_numeric(values, errors="coerce").dropna().astype(int)


@router.get("/archetypes/{archetype}", response_model=list[PlayerSearchSuggestion])
def players_by_archetype(
    archetype: str,
    request: Request,
    limit: int = Query(25, ge=1, le=100),
):
    metadata = getattr(request.app.state, "player_metadata", None)
    if metadata is None:
        if not PLAYER_METADATA_PATH.exists():
            return []
        with PLAYER_METADATA_PATH.open() as f:
            metadata = json.load(f)
    needle = archetype.lower().replace("-", " ")
    matches = []
    for item in metadata.values():
        labels = [str(a).lower().replace("-", " ") for a in item.get("archetypes", [])]
        if needle in labels:
            matches.append(
                PlayerSearchSuggestion(
                    player_id=int(item["player_id"]),
                    player_name=item["player_name"],
                    role=str(item.get("role", "")),
                    career_span=str(item.get("career_span", "")),
                    archetypes=list(item.get("archetypes", [])),
                )
            )
    return matches[:limit]


PLAYER_BOX_KEYS = (
    "pts_per36",
    "reb_per36",
    "ast_per36",
    "stl_per36",
    "blk_per36",
    "tov_per36",
    "ts_pct",
    "efg_pct",
    "fg3a_rate",
    "fta_rate",
    "mpg",
)
LEADER_BOX_SORT_PREFIX = "box_"
LEADER_SORTABLE_KEYS = {
    "apfv",
    "value",
    "value_total",
    "height",
    "weight",
    *SKILL_AXES,
    *(f"{LEADER_BOX_SORT_PREFIX}{key}" for key in PLAYER_BOX_KEYS),
}

LEADER_MIN_QUALIFYING_MINUTES = 300.0


def _is_qualified(profile: dict) -> bool:
    games = float(profile.get("career_games", 0) or 0)
    mpg = profile.get("playstyle_metrics", {}).get("mpg")
    mpg_value = float(mpg.get("value", 0) or 0) if isinstance(mpg, dict) else 0.0
    return games * mpg_value >= LEADER_MIN_QUALIFYING_MINUTES


@router.get("/value-leaders")
def get_value_leaders(request: Request, season: str | None = None, limit: int = Query(8, ge=1, le=40)):
    return value_leaders(_winning_value_index(request), season, limit)


@router.get("/leaders", response_model=PlayerLeadersResponse)
def get_player_leaders(
    request: Request,
    season: str | None = Query(None),
    role: str | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    sort: str = Query("value"),
    order: str = Query("desc"),
):
    if season is not None:
        normalized = normalize_season(season)
        if normalized is None:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid season '{season}'. Use 'YYYY-YY' (e.g. '2024-25') or 'YYYY'.",
            )
        source = _season_bundle(request, normalized).values()
    else:
        source = _profiles(request).values()

    value_index = _winning_value_index(request)
    items = [_with_value(_leader_item(p), value_index, normalized if season is not None else None) for p in source if _is_qualified(p)]
    roles = sorted({i.role for i in items if i.role})

    if role:
        items = [i for i in items if i.role == role]

    sort_key = sort if sort in LEADER_SORTABLE_KEYS else "value"
    descending = order != "asc"
    if sort_key in SKILL_AXES:
        def sort_value(item):
            return item.skill_ratings.get(sort_key, 0.0)
    elif sort_key.startswith(LEADER_BOX_SORT_PREFIX):
        box_key = sort_key[len(LEADER_BOX_SORT_PREFIX):]

        def sort_value(item):
            metric = item.box_score.get(box_key)
            return metric.value if metric is not None else 0.0
    elif sort_key in ("value", "value_total"):
        def sort_value(item):
            metric = getattr(item, sort_key)
            return metric if metric is not None else float("-inf")
    elif sort_key == "height":
        def sort_value(item):
            return height_to_inches(item.height) if item.height else 0.0
    elif sort_key == "weight":
        def sort_value(item):
            return _weight_value(item.weight)
    else:
        def sort_value(item):
            return item.apfv if item.apfv is not None else -1.0

    items.sort(
        key=lambda i: (sort_value(i), i.apfv if i.apfv is not None else -1.0),
        reverse=descending,
    )

    total = len(items)
    total_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    page_items = items[start : start + page_size]

    return PlayerLeadersResponse(
        players=page_items,
        page=page,
        page_size=page_size,
        total=total,
        total_pages=total_pages,
        seasons=_all_player_seasons(request),
        roles=roles,
        sort=sort_key,
        order="desc" if descending else "asc",
    )


def _with_value(item: PlayerLeaderItem, index: dict, season: str | None) -> PlayerLeaderItem:
    fields = winning_value_fields(index, item.player_id, season)
    if not fields:
        return item
    item.value = fields["possession_value"]["per36"]
    item.value_percentile = fields["possession_value"]["percentile"]
    item.value_total = fields["possession_value"]["total"]
    item.value_label = fields["possession_value"]["label"]
    return item


def _weight_value(weight) -> float:
    try:
        return float(weight)
    except (TypeError, ValueError):
        return 0.0


def _metric_value(metric) -> dict:
    if isinstance(metric, dict):
        try:
            return {
                "value": float(metric.get("value", 0.0) or 0.0),
                "percentile": float(metric.get("percentile", 0.0) or 0.0),
            }
        except (TypeError, ValueError):
            return {"value": 0.0, "percentile": 0.0}
    return {"value": 0.0, "percentile": 0.0}


def _leader_item(profile: dict) -> PlayerLeaderItem:
    metrics = profile.get("playstyle_metrics", {}) or {}
    apfv = profile.get("apfv")
    skill_percentiles = {axis: _metric_pctile(metrics.get(axis)) for axis in SKILL_AXES}
    return PlayerLeaderItem(
        player_id=int(profile.get("player_id")),
        player_name=str(profile.get("player_name", "")),
        height=_clean_str(profile.get("height")),
        weight=profile.get("weight"),
        role=_clean_str(profile.get("role")),
        archetypes=list(profile.get("archetypes", []) or []),
        apfv=apfv,
        box_score={key: _metric_value(metrics.get(key)) for key in PLAYER_BOX_KEYS},
        skill_ratings=compute_skill_ratings(skill_percentiles, apfv),
    )


def _clean_str(value):
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _metric_pctile(metric) -> float:
    if isinstance(metric, dict):
        try:
            return float(metric.get("percentile", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _all_player_seasons(request: Request) -> list[str]:
    df = _season_features(request)
    if df is None or df.empty or "SEASON" not in df.columns:
        return []
    seasons = {
        s for s in df["SEASON"].astype(str) if normalize_season(s) is not None
    }
    return sorted(seasons, reverse=True)


@router.get("/{player_id}", response_model=PlayerProfileResponse)
def get_player_profile(
    player_id: int,
    request: Request,
    season: str | None = Query(
        None,
        description="Optional season (e.g. '2024-25' or '2024'). When provided, "
        "returns the same response shape with metrics scoped to that season only.",
    ),
):
    if season is not None:
        return PlayerProfileResponse(**_season_profile_payload(player_id, season, request))

    pid_str = str(player_id)
    profile = _profiles(request).get(pid_str)
    if profile is None:
        raise HTTPException(
            status_code=404,
            detail=f"Player profile not found. Build {PLAYER_PROFILES_PATH.name} first.",
        )


    has_missing_bio = (
        profile.get("height") is None
        or profile.get("weight") is None
        or profile.get("draft_year") is None
        or profile.get("draft_position") is None
    )
    
    if has_missing_bio:
        updated_profile, role = _fetch_and_populate_missing_bio(player_id, profile)
        if role:
            _update_cached_files(request, pid_str, updated_profile, role)
            profile = updated_profile

    return PlayerProfileResponse(**_profile_response_payload(profile, request))


@router.get("/{player_id}/seasons")
def get_player_seasons(player_id: int, request: Request):
    """Return the seasons (most recent first) this player has stats for.

    Used by the profile page to populate the season-selection dropdown so it
    only offers seasons the player actually played.
    """
    df = _season_features(request)
    if df.empty or "SEASON" not in df.columns or "PLAYER_ID" not in df.columns:
        return {"seasons": []}

    import pandas as pd

    pids = pd.to_numeric(df["PLAYER_ID"], errors="coerce")
    frame = df[pids == player_id]
    seasons = sorted(
        {s for s in frame["SEASON"].astype(str) if normalize_season(s) is not None},
        reverse=True,
    )
    return {"seasons": seasons}


@router.get("/{player_id}/similar", response_model=list[SimilarPlayer])
def get_similar_players(player_id: int, request: Request):
    profile = _profiles(request).get(str(player_id))
    if profile is None:
        raise HTTPException(status_code=404, detail="Player profile not found.")
    return [SimilarPlayer(**p) for p in profile.get("similar_players", [])]


def _profiles(request: Request) -> dict:
    profiles = getattr(request.app.state, "player_profiles", None)
    if profiles is not None:
        return profiles
    if not PLAYER_PROFILES_PATH.exists():
        return {}
    with PLAYER_PROFILES_PATH.open() as f:
        return json.load(f)


SIMILAR_PLAYERS_SHOWN = 4
_season_pool_lock = threading.Lock()


def season_pool(app):
    pool = getattr(app.state, "season_similarity_pool", None)
    if pool is not None:
        return pool
    with _season_pool_lock:
        pool = getattr(app.state, "season_similarity_pool", None)
        if pool is None:
            pool = build_season_pool(_app_season_features(app))
            app.state.season_similarity_pool = pool
    return pool


def _season_features(request: Request):
    return _app_season_features(request.app)


def _app_season_features(app):
    df = getattr(app.state, "player_season_features", None)
    if df is not None:
        return df
    import pandas as pd

    if not PLAYER_SEASON_FEATURES_PATH.exists():
        df = pd.DataFrame()
    else:
        try:
            df = pd.read_parquet(PLAYER_SEASON_FEATURES_PATH, engine="fastparquet")
        except Exception:
            df = pd.read_parquet(PLAYER_SEASON_FEATURES_PATH)
    app.state.player_season_features = df
    return df


def _winning_value_index(request: Request) -> dict:
    index = getattr(request.app.state, "winning_value_index", None)
    if index is None:
        index = build_winning_value_index(_season_features(request))
        request.app.state.winning_value_index = index
    return index


def _player_roles(request: Request) -> dict[int, str]:
    metadata = getattr(request.app.state, "player_metadata", None)
    if metadata is None and PLAYER_METADATA_PATH.exists():
        with PLAYER_METADATA_PATH.open() as f:
            metadata = json.load(f)
    return {int(pid): entry.get("role") for pid, entry in (metadata or {}).items() if entry.get("role")}


def _advanced_index(request: Request) -> dict:
    index = getattr(request.app.state, "advanced_index", None)
    if index is None:
        import pandas as pd

        pbp = pd.read_parquet(PLAYER_PBP_FEATURES_PATH) if PLAYER_PBP_FEATURES_PATH.exists() else pd.DataFrame(columns=["PLAYER_ID", "SEASON"])
        index = build_advanced_index(_season_features(request), pbp, _player_roles(request))
        request.app.state.advanced_index = index
    return index


def _advanced_fields(request: Request, player_id, season: str | None) -> dict:
    role = _player_roles(request).get(int(player_id))
    advanced = advanced_profile_fields(_advanced_index(request), player_id, season, role)
    return {"advanced_profile": advanced, "badges": player_badges(advanced)}


def _season_bundle(request: Request, season: str) -> dict:
    """Return (and cache) the per-player payloads for a single season."""
    cache = getattr(request.app.state, "season_bundles", None)
    if cache is None:
        cache = {}
        request.app.state.season_bundles = cache
    if season in cache:
        return cache[season]

    df = _season_features(request)
    if df.empty or "SEASON" not in df.columns:
        raise HTTPException(
            status_code=404,
            detail=f"Season features unavailable. Build {PLAYER_SEASON_FEATURES_PATH.name} first.",
        )
    frame = df[df["SEASON"] == season]
    if frame.empty:
        seasons = sorted(df["SEASON"].astype(str).unique())
        raise HTTPException(
            status_code=404,
            detail=f"No data for season '{season}'. Available: {seasons[0]} to {seasons[-1]}.",
        )
    bundle = build_season_bundle(frame, _profiles(request))
    cache[season] = bundle
    return bundle


def _season_profile_payload(player_id: int, season: str, request: Request) -> dict:
    normalized = normalize_season(season)
    if normalized is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid season '{season}'. Use 'YYYY-YY' (e.g. '2024-25') or 'YYYY'.",
        )
    bundle = _season_bundle(request, normalized)
    payload = bundle.get(str(player_id))
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"Player {player_id} has no data for season '{normalized}'.",
        )
    payload = dict(payload)
    payload["playstyle_metrics"] = _normalize_playstyle_metrics(payload.get("playstyle_metrics", {}))
    payload["skill_ratings"] = compute_skill_ratings(
        {axis: _metric_pctile(payload["playstyle_metrics"].get(axis)) for axis in SKILL_AXES},
        payload.get("apfv"),
    )
    payload.update(winning_value_fields(_winning_value_index(request), player_id, normalized))
    payload.update(_advanced_fields(request, player_id, normalized))
    payload["similar_players"] = similar_player_seasons(season_pool(request.app), player_id, normalized, SIMILAR_PLAYERS_SHOWN)
    return payload


def _profile_response_payload(profile: dict, request: Request = None) -> dict:
    payload = dict(profile)
    payload["career_teams"] = _collapse_career_teams(payload.get("career_teams", []))
    payload["similar_players"] = list(payload.get("similar_players") or [])[:SIMILAR_PLAYERS_SHOWN]
    payload["playstyle_metrics"] = _normalize_playstyle_metrics(payload.get("playstyle_metrics", {}))
    if "pfv" not in payload or payload["pfv"] is None:
        payload["pfv"] = calculate_pfv(remove_mpg_adjustment_from_metrics(payload["playstyle_metrics"]))
    payload.pop("npfv", None)
    if "apfv" not in payload or payload["apfv"] is None:
        all_adjusted_pfvs = getattr(request.app.state, "player_all_adjusted_pfvs", []) if request else []
        all_height_buckets = getattr(request.app.state, "player_all_height_buckets", []) if request else []
        if all_adjusted_pfvs and all_height_buckets:
            h_bucket = height_bucket(payload.get("height"))
            group_vals = [val for val, hb in zip(all_adjusted_pfvs, all_height_buckets) if hb == h_bucket]
            player_adjusted_pfv = calculate_adjusted_pfv(remove_mpg_adjustment_from_metrics(payload["playstyle_metrics"]))
            if player_adjusted_pfv not in group_vals:
                group_vals.append(player_adjusted_pfv)
            payload["apfv"] = calculate_apfv(player_adjusted_pfv, group_vals)
        else:
            payload["apfv"] = 0.0
    payload["skill_ratings"] = compute_skill_ratings(
        {axis: _metric_pctile(payload["playstyle_metrics"].get(axis)) for axis in SKILL_AXES},
        payload.get("apfv"),
    )
    if request is not None:
        payload.update(winning_value_fields(_winning_value_index(request), payload.get("player_id")))
        payload.update(_advanced_fields(request, payload.get("player_id"), None))
    return payload


def _normalize_playstyle_metrics(metrics: dict) -> dict:
    normalized = {}
    for key in PLAYSTYLE_METRIC_KEYS:
        item = metrics.get(key, {})
        if isinstance(item, dict):
            normalized[key] = {
                "value": float(item.get("value", 0.0) or 0.0),
                "percentile": float(item.get("percentile", 0.0) or 0.0),
            }
        else:
            normalized[key] = {
                "value": float(item or 0.0),
                "percentile": 0.0,
            }
    return normalized


def _collapse_career_teams(career_teams: list) -> list[str]:
    out: list[str] = []
    for item in career_teams:
        if isinstance(item, dict):
            abbreviation = str(item.get("abbreviation", "")).strip()
        else:
            abbreviation = str(item).strip()
        if abbreviation and abbreviation not in out:
            out.append(abbreviation)
    return out


def _fetch_and_populate_missing_bio(player_id: int, profile: dict):
    from nba_api.stats.endpoints import commonplayerinfo
    
    try:

        endpoint = commonplayerinfo.CommonPlayerInfo(
            player_id=player_id,
            timeout=5,
        )
        df = endpoint.common_player_info.get_data_frame()
        if not df.empty:
            row = df.iloc[0].to_dict()
            height = row.get("HEIGHT")
            weight = row.get("WEIGHT")
            draft_year = row.get("DRAFT_YEAR")
            draft_number = row.get("DRAFT_NUMBER")
            raw_pos = row.get("POSITION")
            
            from analytics.player_profiles.features import position_group
            mapped_pos = position_group(raw_pos)
            if mapped_pos == "G":
                fallback_h, fallback_w = "6-3", 190.0
            elif mapped_pos == "B":
                fallback_h, fallback_w = "6-10", 240.0
            else:
                fallback_h, fallback_w = "6-7", 215.0

            def clean_val(v):
                if v is None or str(v).strip() == "" or str(v).lower() in ("nan", "none"):
                    return None
                val_str = str(v).strip()
                if val_str.lower() == "undrafted":
                    return "Undrafted"
                try:
                    return int(float(val_str))
                except ValueError:
                    return val_str

            clean_weight = clean_val(weight)
            if clean_weight is None:
                clean_weight = fallback_w

            clean_height = height if (height and str(height).strip()) else fallback_h
            clean_draft_year = clean_val(draft_year)
            clean_draft_pos = clean_val(draft_number)

            profile["height"] = clean_height
            profile["weight"] = clean_weight
            profile["draft_year"] = clean_draft_year
            profile["draft_position"] = clean_draft_pos

            legacy_positions = {"", "G", "W", "B", "F", "C", "G-F", "F-G", "F-C", "C-F", "GUARD", "FORWARD", "CENTER"}
            current_role = str(profile.get("role", "")).upper()
            if not profile.get("role") or current_role in legacy_positions:
                profile["role"] = mapped_pos
                ret_pos = mapped_pos
            else:
                ret_pos = profile["role"]

            return profile, ret_pos
    except Exception as e:
        print(f"  [WARN] Failed to fetch on-demand player info for {player_id}: {e}")
    return profile, None


def _update_cached_files(request: Request, player_id: str, profile: dict, role=None):
    profiles = _profiles(request)
    profiles[player_id] = profile
    
    metadata = getattr(request.app.state, "player_metadata", None)
    if metadata is None and PLAYER_METADATA_PATH.exists():
        try:
            with PLAYER_METADATA_PATH.open() as f:
                metadata = json.load(f)
                request.app.state.player_metadata = metadata
        except Exception:
            pass
            
    if metadata is not None and player_id in metadata:
        if role:
            metadata[player_id]["role"] = role
            
    try:
        with PLAYER_PROFILES_PATH.open("w") as f:
            json.dump(profiles, f)
        if metadata is not None:
            with PLAYER_METADATA_PATH.open("w") as f:
                json.dump(metadata, f)
    except Exception as e:
        print(f"  [WARN] Failed to save updated player profiles/metadata: {e}")
