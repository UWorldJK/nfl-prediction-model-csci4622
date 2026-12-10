"""Cache 2015–2025 player stats and snaps for the chronological experiment.

The original data/raw and data/processed files are left intact.
"""

from pathlib import Path

import nflreadpy as nfl


def main():
    destination = Path("data/extended/raw")
    destination.mkdir(parents=True, exist_ok=True)
    for season in range(2015, 2026):
        for name, loader in [("weekly_stats", nfl.load_player_stats),
                             ("snap_counts", nfl.load_snap_counts)]:
            path = destination / f"{name}_{season}.parquet"
            if path.exists():
                print(f"Cached: {path}", flush=True)
                continue
            frame = loader([season]).to_pandas()
            if frame.empty:
                raise ValueError(f"No {name} available for {season}")
            frame.to_parquet(path, index=False)
            print(f"Saved {path}: {len(frame):,} rows", flush=True)


if __name__ == "__main__":
    main()
