from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

NICKNAMES = {
    "kd": "kevin durant",
    "slim reaper": "kevin durant",
    "lbj": "lebron james",
    "bron": "lebron james",
    "king james": "lebron james",
    "cp3": "chris paul",
    "ad": "anthony davis",
    "steph": "stephen curry",
    "chef curry": "stephen curry",
    "dame": "damian lillard",
    "melo": "carmelo anthony",
    "shaq": "shaquille o neal",
    "greek freak": "giannis antetokounmpo",
    "joker": "nikola jokic",
    "wemby": "victor wembanyama",
    "the beard": "james harden",
    "boogie": "demarcus cousins",
    "dwade": "dwyane wade",
    "d wade": "dwyane wade",
    "kg": "kevin garnett",
    "tmac": "tracy mcgrady",
    "t mac": "tracy mcgrady",
    "ai": "allen iverson",
    "the answer": "allen iverson",
    "mj": "michael jordan",
    "timmy": "tim duncan",
    "dirk": "dirk nowitzki",
    "pg13": "paul george",
    "spida": "donovan mitchell",
    "ant": "anthony edwards",
    "ant man": "anthony edwards",
    "jimmy buckets": "jimmy butler",
    "zion": "zion williamson",
    "the brow": "anthony davis",
}

TEAM_CODES = {
    "atl", "bkn", "bos", "cha", "chh", "chi", "cle", "dal", "den", "det", "gsw", "hou",
    "ind", "lac", "lal", "mem", "mia", "mil", "min", "njn", "noh", "nok", "nop", "nyk",
    "okc", "orl", "phi", "phx", "por", "sac", "sas", "sea", "tor", "uta", "van", "was",
}

TEAM_ALIASES = {
    "nets": "bkn", "celtics": "bos", "hornets": "cha", "bulls": "chi", "cavs": "cle",
    "cavaliers": "cle", "mavs": "dal", "mavericks": "dal", "nuggets": "den", "pistons": "det",
    "warriors": "gsw", "dubs": "gsw", "rockets": "hou", "pacers": "ind", "clippers": "lac",
    "lakers": "lal", "grizzlies": "mem", "heat": "mia", "bucks": "mil", "wolves": "min",
    "timberwolves": "min", "pelicans": "nop", "knicks": "nyk", "thunder": "okc", "magic": "orl",
    "sixers": "phi", "76ers": "phi", "suns": "phx", "blazers": "por", "trail blazers": "por",
    "kings": "sac", "spurs": "sas", "raptors": "tor", "jazz": "uta", "wizards": "was",
}

MIN_SCORE = 60.0


def fold_name(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(value))
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    stripped = re.sub(r"['’.]", "", stripped)
    return re.sub(r"[^a-z0-9]+", " ", stripped).strip()


def _initials(tokens: list[str]) -> str:
    return "".join(token[0] for token in tokens if token)


def _ordered_prefixes(query_tokens: list[str], name_tokens: list[str]) -> bool:
    position = 0
    for q in query_tokens:
        while position < len(name_tokens) and not name_tokens[position].startswith(q):
            position += 1
        if position == len(name_tokens):
            return False
        position += 1
    return True


def name_match_score(needle: str, haystack: str) -> float:
    if not needle or not haystack:
        return 0.0
    if needle == haystack:
        return 120.0
    tokens = haystack.split()
    query_tokens = needle.split()
    compact_needle = needle.replace(" ", "")
    compact_haystack = haystack.replace(" ", "")
    if compact_needle == compact_haystack:
        return 119.0
    if needle in tokens:
        return 115.0
    if len(query_tokens) > 1 and _ordered_prefixes(query_tokens, tokens):
        return 112.0
    if any(token.startswith(needle) for token in tokens):
        return 110.0
    if len(compact_needle) >= 2 and " " not in needle and compact_needle == _initials(tokens):
        return 109.0
    if compact_haystack.startswith(compact_needle):
        return 105.0
    if compact_needle in compact_haystack:
        return 100.0
    if len(compact_needle) < 3:
        return 0.0
    best_token = max((fuzz.ratio(needle, token) for token in tokens), default=0.0)
    whole = fuzz.ratio(compact_needle, compact_haystack)
    token_set = fuzz.token_set_ratio(needle, haystack)
    partial = fuzz.partial_ratio(compact_needle, compact_haystack) if len(compact_needle) >= 4 else 0.0
    return max(whole, token_set, best_token * 0.95, partial * 0.9)


def _career_end(profile: dict) -> int:
    span = str(profile.get("career_span", ""))
    years = re.findall(r"(\d{4})-\d{2}", span)
    return int(years[-1]) if years else 0


def _team_matches(team: str, metadata: dict, profiles: dict) -> dict[str, float]:
    scored: dict[str, float] = {}
    latest = max((_career_end(p) for p in profiles.values()), default=0)
    for pid, profile in profiles.items():
        if pid not in metadata:
            continue
        teams = [str(t).lower() for t in profile.get("career_teams", []) or []]
        if team not in teams:
            continue
        recency = _career_end(profile)
        current = bool(teams) and teams[-1] == team and recency >= latest - 1
        quality = float(profile.get("apfv") or 0.0)
        scored[pid] = (110.5 if current else 90.0) + 0.49 * quality
    return scored


def rank_player_search(query: str, metadata: dict, limit: int, profiles: dict | None = None) -> list[tuple[str, float]]:
    needle = fold_name(query)
    if not needle:
        return []
    targets = [needle]
    nickname = NICKNAMES.get(needle)
    if nickname:
        targets.append(nickname)

    scores: dict[str, float] = {}
    for pid, item in metadata.items():
        haystack = fold_name(item.get("player_name", ""))
        best = max(name_match_score(target, haystack) for target in targets)
        if nickname and name_match_score(nickname, haystack) >= 119.0:
            best = max(best, 118.0)
        if best >= MIN_SCORE:
            scores[str(pid)] = best

    team = TEAM_ALIASES.get(needle, needle if needle in TEAM_CODES else None)
    if team and profiles:
        for pid, score in _team_matches(team, metadata, profiles).items():
            scores[pid] = max(scores.get(pid, 0.0), score)

    ranked = sorted(
        scores.items(),
        key=lambda match: (-match[1], str(metadata[match[0]].get("player_name", "")).lower(), int(match[0])),
    )
    return ranked[:limit]
