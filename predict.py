# predict.py
import pandas as pd
import numpy as np
import pickle
import argparse

POSITION = 'WR'

# ── Load model ─────────────────────────────────────────────────
with open(f"models/{POSITION.lower()}_model.pkl",   'rb') as f: model   = pickle.load(f)
with open(f"models/{POSITION.lower()}_imputer.pkl", 'rb') as f: imputer = pickle.load(f)
features = pd.read_pickle(f"models/{POSITION.lower()}_features.pkl")

# ── Load data ──────────────────────────────────────────────────
df = pd.read_parquet(f"data/processed/{POSITION.lower()}_data.parquet")
df = df[df['fantasy_points_ppr'].notna()].copy()

# ── Parse args ─────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--player', type=str, default=None,
                    help='Filter to a specific player (partial match ok)')
parser.add_argument('--season', type=int, default=None,
                    help='Filter to a specific season')
parser.add_argument('--n',      type=int, default=1,
                    help='Number of random games to predict (default 1)')
args = parser.parse_args()

pool = df.copy()
if args.player:
    pool = pool[pool['player_display_name'].str.contains(args.player, case=False, na=False)]
    if pool.empty:
        print(f"No players found matching '{args.player}'")
        exit(1)
if args.season:
    pool = pool[pool['season'] == args.season]
    if pool.empty:
        print(f"No games found for season {args.season}")
        exit(1)

sample = pool.sample(n=min(args.n, len(pool)), random_state=None)

# ── Predict ────────────────────────────────────────────────────
avail_features = [f for f in features if f in df.columns]
X_imp = imputer.transform(sample[avail_features])
preds = model.predict(X_imp)

# ── Display ────────────────────────────────────────────────────
print(f"\n{'─'*50}")
print(f"  NFL Fantasy Points PPR — {POSITION} Predictions")
print(f"{'─'*50}")

for i, (idx, row) in enumerate(sample.iterrows()):
    actual    = row['fantasy_points_ppr']
    predicted = preds[i]
    error     = predicted - actual

    print(f"\n  Player:    {row['player_display_name']}")
    print(f"  Game:      Week {int(row['week'])}, {int(row['season'])}")
    print(f"  Predicted: {predicted:.1f} pts")
    print(f"  Actual:    {actual:.1f} pts")
    print(f"  Error:     {error:+.1f} pts")

    if args.n > 1:
        print(f"\n{'─'*50}")

# ── Summary if multiple games ──────────────────────────────────
if args.n > 1:
    actuals = sample['fantasy_points_ppr'].values
    mae     = np.mean(np.abs(actuals - preds))
    print(f"\n  Summary ({args.n} games):")
    print(f"  MAE: {mae:.2f} pts")
    print(f"{'─'*50}\n")