from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from config import TEAM_FACTORS_PATH

RAW_DIR = APP_ROOT / "data" / "pbp" / "raw"
FACTOR_COLUMNS = [
    "TEAM_ID", "GP", "EFG_PCT", "FTA_RATE", "TM_TOV_PCT", "OREB_PCT",
    "OPP_EFG_PCT", "OPP_FTA_RATE", "OPP_TOV_PCT", "OPP_OREB_PCT",
]


def season_abbreviations(season_dir: Path) -> pd.DataFrame:
    path = season_dir / "advanced.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["TEAM_ID", "TEAM_ABBREVIATION"])
    players = pd.read_parquet(path, columns=["TEAM_ID", "TEAM_ABBREVIATION"])
    return players.groupby("TEAM_ID")["TEAM_ABBREVIATION"].agg(lambda s: s.mode().iat[0]).reset_index()


def main() -> None:
    frames = []
    for season_dir in sorted(RAW_DIR.iterdir()):
        path = season_dir / "team_four_factors.parquet"
        if not path.exists():
            continue
        factors = pd.read_parquet(path)[FACTOR_COLUMNS]
        factors = factors.merge(season_abbreviations(season_dir), on="TEAM_ID", how="left")
        factors["SEASON"] = season_dir.name
        frames.append(factors)
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(TEAM_FACTORS_PATH, index=False)
    print(f"Wrote {len(table)} team-seasons from {len(frames)} seasons to {TEAM_FACTORS_PATH}")


if __name__ == "__main__":
    main()
