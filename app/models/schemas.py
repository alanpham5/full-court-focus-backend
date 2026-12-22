from __future__ import annotations

from typing import Optional, Union

from pydantic import BaseModel


class Badge(BaseModel):
    id: str
    label: str
    emoji: str
    description: str


class StatLeader(BaseModel):
    player_id: int
    name: str
    value: float


class StatLeaders(BaseModel):
    ppg: StatLeader
    apg: StatLeader
    rpg: StatLeader
    spg: StatLeader
    bpg: StatLeader
    fg3_pct: StatLeader


class SimilarTeam(BaseModel):
    team_id: int
    team_name: str
    abbreviation: str
    season: str
    similarity_pct: float
    record: str


class StyleVector(BaseModel):
    pace: float
    three_point_volume: float
    paint: float
    defense: float
    playmaking: float
    rebounding: float


class TeamProfileResponse(BaseModel):
    team_id: int
    team_name: str
    season: str
    record: str
    win_pct: float
    style_vector: StyleVector
    badges: list[Badge]
    leaders: StatLeaders
    similar_teams: list[SimilarTeam]


class SearchSuggestion(BaseModel):
    team_id: int
    team_name: str
    abbreviation: str


class BadgeExemplarTeam(BaseModel):
    team_id: int
    team_name: str
    abbreviation: str
    record: str
    exemplar_score: float


class BadgeLeaderEntry(BaseModel):
    badge: Badge
    top: Optional[BadgeExemplarTeam] = None
    runner_up: Optional[BadgeExemplarTeam] = None


class SeasonBadgeLeadersResponse(BaseModel):
    season: str
    badges: list[BadgeLeaderEntry]


class EraSimilarTeamsResponse(BaseModel):
    team_id: int
    season: str
    era: str
    similar_teams: list[SimilarTeam]


class LineupPlayer(BaseModel):
    player_id: int
    name: str
    roles: list[str]
    gp: int
    mpg: float


class StartingLineupResponse(BaseModel):
    team_id: int
    season: str
    source: str
    lineup_mpg: Optional[float] = None
    starters: list[LineupPlayer]


class CareerTeam(BaseModel):
    team_id: int
    abbreviation: str
    team_name: str
    season: str


class PlayerMetricValue(BaseModel):
    value: float
    percentile: float


class PlayerPlaystyleMetrics(BaseModel):
    pts_per36: PlayerMetricValue
    ast_per36: PlayerMetricValue
    reb_per36: PlayerMetricValue
    stl_per36: PlayerMetricValue
    blk_per36: PlayerMetricValue
    tov_per36: PlayerMetricValue
    ts_pct: PlayerMetricValue
    efg_pct: PlayerMetricValue
    ast_pct: PlayerMetricValue
    fg3a_rate: PlayerMetricValue
    fta_rate: PlayerMetricValue
    mpg: PlayerMetricValue


class PossessionValueComponents(BaseModel):
    scoring: float
    playmaking: float
    ball_security: float
    rebounding: float
    defense: float
    impact: float = 0.0
    role: float = 0.0


class PossessionValueDetails(BaseModel):
    rim_protection: float = 0.0
    deflections: float = 0.0
    charges: float = 0.0
    hockey_assists: float = 0.0
    on_off: float = 0.0


class ShotTypeValue(BaseModel):
    key: str
    points: float
    made: float
    attempts: float


class ShotZoneValue(BaseModel):
    key: str
    made: float
    attempts: float
    pct: Optional[float] = None
    league_pct: Optional[float] = None
    share: Optional[float] = None
    league_share: Optional[float] = None


class PlayTypeValue(BaseModel):
    key: str
    label: str
    share: float
    per36: float
    ppp: float
    league_ppp: float


class PossessionValuePart(BaseModel):
    key: str
    value: float
    rate: Optional[float] = None
    league: Optional[float] = None


class PossessionValue(BaseModel):
    per36: float
    raw_per36: float = 0.0
    minutes_per_game: float = 0.0
    percentile: float
    total: float = 0.0
    components: PossessionValueComponents
    details: PossessionValueDetails = PossessionValueDetails()
    tracked: bool = False
    shots: list[ShotTypeValue] = []
    zones: list[ShotZoneValue] = []
    play_types: list[PlayTypeValue] = []
    label: str = ""
    skill_ranks: dict[str, float] = {}
    breakdown: dict[str, list[PossessionValuePart]] = {}
    ranks: dict[str, dict[str, int]] = {}
    height_group: Optional[str] = None
    height_pool: int = 0


class ValueMapPoint(BaseModel):
    id: int
    name: str
    group: Optional[str] = None
    value: float
    scoring: float
    playmaking: float = 0.0
    rebounding: float = 0.0
    defense: float = 0.0


class ImpactTimelinePoint(BaseModel):
    season: str
    team: str
    minutes: int
    pva_per36: float
    pva_percentile: float
    pva_total: float = 0.0


class AdvancedMetric(BaseModel):
    key: str
    category: str
    label: str
    value: float
    display: str
    unit: str
    direction: str
    percentile: float | None = None
    role_percentile: float | None = None
    reliability: float
    stabilizes_at: int
    year_to_year: float
    definition: str
    why: str


class AdvancedCategory(BaseModel):
    key: str
    label: str


class AdvancedNote(BaseModel):
    category: str
    text: str


class AdvancedProfile(BaseModel):
    scope: str
    role: str | None = None
    categories: list[AdvancedCategory]
    metrics: list[AdvancedMetric]
    notes: list[AdvancedNote] = []


class PlayerBadge(BaseModel):
    id: str
    label: str
    category: str
    tier: str
    percentile: float
    detail: str
    rank_text: str


class SimilarPlayer(BaseModel):
    player_id: int
    player_name: str
    similarity_score: float
    career_span: str
    explanation: str
    season: Optional[str] = None


class PlayerProfileResponse(BaseModel):
    player_id: int
    player_name: str
    height: Optional[str] = None
    weight: Optional[Union[str, int]] = None
    draft_year: Optional[Union[str, int]] = None
    draft_position: Optional[Union[str, int]] = None
    role: Optional[str] = None
    career_teams: list[str]
    career_span: str
    career_games: int
    archetypes: list[str]
    playstyle_metrics: PlayerPlaystyleMetrics
    skill_ratings: dict[str, float]
    pfv: Optional[float] = None
    apfv: Optional[float] = None
    possession_value: Optional[PossessionValue] = None
    value_map: list[ValueMapPoint] = []
    impact_timeline: list[ImpactTimelinePoint] = []
    advanced_profile: AdvancedProfile | None = None
    badges: list[PlayerBadge] = []
    similar_players: list[SimilarPlayer]


class PlayerSearchSuggestion(BaseModel):
    player_id: int
    player_name: str
    role: str
    career_span: str
    archetypes: list[str]
    current_season: Optional[str] = None


class LeaderSkill(BaseModel):
    value: float
    percentile: Optional[float] = None


class LeaderAdvancedMetric(BaseModel):
    value: float
    display: str
    percentile: Optional[float] = None


class LeaderBadge(BaseModel):
    id: str
    label: str
    tier: str
    rank_text: str


class LeaderAdvancedColumn(BaseModel):
    key: str
    label: str
    category: str
    unit: str
    direction: str
    definition: str


class PlayerLeaderItem(BaseModel):
    player_id: int
    player_name: str
    team: Optional[str] = None
    role: Optional[str] = None
    gp: int
    mpg: float
    minutes: int
    value: float
    value_raw: float
    value_role: float
    value_percentile: float
    value_total: float
    value_label: str
    skills: dict[str, LeaderSkill]
    box: dict[str, Optional[float]]
    advanced: dict[str, LeaderAdvancedMetric]
    badges: list[LeaderBadge]


class PlayerLeadersResponse(BaseModel):
    players: list[PlayerLeaderItem]
    page: int
    page_size: int
    total: int
    total_pages: int
    seasons: list[str]
    roles: list[str]
    sort: str
    order: str
    advanced_columns: list[LeaderAdvancedColumn]


class LineupSearchPlayer(BaseModel):
    player_id: int
    name: str
    team_abbreviation: str
    role: str
    pts_per36: float
    mpg: float
    is_prospect: bool = False
    prospect_id: Optional[str] = None
    counterpart_id: Optional[int] = None
    counterpart_name: Optional[str] = None


class LineupSynergyRequest(BaseModel):
    season: str
    player_ids: list[int]


class LineupSynergyPlayer(BaseModel):
    player_id: int
    name: str
    role: str
    archetypes: list[str]
    pts_per36: float
    ast_per36: float
    reb_per36: float
    stl_per36: float
    blk_per36: float
    fg3a_rate: float
    fg3m_per36: float = 0.0
    is_prospect: bool = False
    prospect_id: Optional[str] = None
    counterpart_id: Optional[int] = None
    counterpart_name: Optional[str] = None
    value_per36: Optional[float] = None
    value_percentile: Optional[float] = None
    value_components: dict[str, float] = {}
    value_label: Optional[str] = None


class LineupSynergyBreakdown(BaseModel):
    playmaking: float
    spacing: float
    interior: float
    defense: float
    overlap: float


class ProjectedWinRange(BaseModel):
    low: float
    high: float


class LineupModelContext(BaseModel):
    comparison_lineups: int
    seasons: int
    first_season: str
    last_season: str
    validation_mae: float
    interval_coverage: float


class SimilarLineupStarter(BaseModel):
    player_id: int
    name: str
    roles: list[str]


class SimilarLineupTeam(BaseModel):
    team_id: int
    team_name: str
    abbreviation: str
    season: str
    similarity_pct: float
    record: str
    style_vector: StyleVector
    starters: list[SimilarLineupStarter]


class LineupSynergyResponse(BaseModel):
    season: str
    players: list[LineupSynergyPlayer]
    style_vector: StyleVector
    synergy_score: float
    quality_score: float
    fit_score: float
    projected_win_pct: float
    projected_win_range: ProjectedWinRange
    fit_delta_win_pct: float
    model_context: LineupModelContext
    synergy_breakdown: LineupSynergyBreakdown
    strengths: list[str]
    weaknesses: list[str]
    strength_traits: list[str] = []
    weakness_traits: list[str] = []
    similar_teams: list[SimilarLineupTeam]


class TeamQuality(BaseModel):
    net_rating: float
    net_rank: int
    net_all_time_percentile: float
    offense_rating: float
    offense_vs_league: float
    offense_rank: int
    defense_rating: float
    defense_vs_league: float
    defense_rank: int
    games: int
    wins: int
    expected_wins: float
    pace: float
    margin_per_game: float


class TeamFactor(BaseModel):
    key: str
    label: str
    unit: str
    value: float
    league: float
    points: float


class TeamFactors(BaseModel):
    offense: list[TeamFactor]
    defense: list[TeamFactor]
    offense_other: float
    defense_other: Optional[float] = None


class TeamStyleMetric(BaseModel):
    key: str
    label: str
    unit: str
    percent: bool
    value: float
    league: float
    rank: int
    high: str
    low: str


class TeamContributor(BaseModel):
    player_id: int
    name: str
    minutes: int
    games: int
    per36: float
    per_game: float
    minutes_share: float


class TeamContributorRest(BaseModel):
    count: int
    per_game: float


class TeamContributors(BaseModel):
    players: list[TeamContributor]
    rest: Optional[TeamContributorRest] = None
    roster_per_game: Optional[float] = None
    average_roster_per_game: Optional[float] = None
    average_per36: Optional[float] = None


class TeamReportResponse(BaseModel):
    team_id: int
    season: str
    teams_in_season: int
    quality: TeamQuality
    factors: TeamFactors
    style: list[TeamStyleMetric]
    contributors: TeamContributors
