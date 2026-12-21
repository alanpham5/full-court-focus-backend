from __future__ import annotations

import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from analytics.player_profiles.pbp_features import build_pbp_features
from analytics.player_profiles.player_indexes import rebuild_player_indexes

RAW_DIR = APP_ROOT / "data" / "pbp" / "raw"
OUTPUT = APP_ROOT / "data" / "static" / "player_pbp_features.parquet"


def main() -> None:
    features = build_pbp_features(RAW_DIR)
    features.to_parquet(OUTPUT, index=False)
    print(f"Wrote {len(features)} player-seasons, {len(features.columns)} columns to {OUTPUT}")
    rebuild_player_indexes()
    print("Rebuilt player_indexes.json.gz")


if __name__ == "__main__":
    main()
