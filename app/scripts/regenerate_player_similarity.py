from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

_APP_ROOT = Path(__file__).resolve().parents[1]
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

from analytics.player_profiles.player_indexes import read_pbp_features, read_season_features  # noqa: E402
from analytics.player_profiles.similarity import build_career_similarity_index, career_roles  # noqa: E402
from config import PLAYER_CAREER_FEATURES_PATH, PLAYER_PROFILES_PATH  # noqa: E402

K_SIMILAR = 10


def main() -> None:
    started = time.time()
    career = pd.read_parquet(PLAYER_CAREER_FEATURES_PATH)
    similar = build_career_similarity_index(
        career,
        read_season_features(),
        read_pbp_features(),
        career_roles(career),
        k=K_SIMILAR,
    )
    profiles = json.loads(PLAYER_PROFILES_PATH.read_text())
    updated = 0
    for pid, profile in profiles.items():
        if pid in similar:
            profile["similar_players"] = similar[pid]
            updated += 1
    PLAYER_PROFILES_PATH.write_text(json.dumps(profiles, separators=(",", ":")))
    print(f"Updated similar players for {updated} of {len(profiles)} profiles in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
