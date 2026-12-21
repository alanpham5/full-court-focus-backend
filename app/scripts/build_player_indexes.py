from __future__ import annotations

import sys
import time
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from analytics.player_profiles.player_indexes import rebuild_player_indexes
from config import PLAYER_INDEXES_PATH


def main() -> None:
    started = time.time()
    indexes = rebuild_player_indexes()
    size_mb = PLAYER_INDEXES_PATH.stat().st_size / 1e6
    print(
        f"Wrote {len(indexes['winning_value']['seasons'])} value seasons and "
        f"{len(indexes['advanced']['seasons'])} advanced seasons to {PLAYER_INDEXES_PATH.name} "
        f"({size_mb:.1f} MB) in {time.time() - started:.1f}s"
    )


if __name__ == "__main__":
    main()
