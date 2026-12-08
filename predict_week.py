# predict_week.py
import pandas as pd
import numpy as np
import pickle
import argparse
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

POSITION = 'WR'

# ── Load model ─────────────────────────────────────────────────
with open(f"models/{POSITION.lower()}_model.pkl",   'rb') as f: model   = pickle.load(f)
with open(f"models/{POSITION.lower()}_imputer.pkl", 'rb') as f: imputer = pickle.load(f)
features = pd.read_pickle(f"models/{POSITION.lower()}_features.pkl")

# ── Args ───────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--season', type=int, required=True, help='e.g. 2024')
parser.add_argument('--week',   type=int, required=True, help='e.g. 10')
parser.add_argument('--min_snaps', type=float, default=0.3,
                    help='Min snap%% to include (filters out inactive players, default 0.3)')
parser.add_argument('--top', type=int, default=None,
                    help='Only show top N players by predicted points')
args = parser.parse_args()

# ── Load data ──────────────────────────────────────────────────
df = pd.read_parquet(f"data/processed/{POSITION.lower()}_data.parquet")

week_df = df[(df['season'] == args.season) & (df['week'] == args.week)].copy()

if week_df.empty:
    print(f"No data found for {args.season} Week {args.week}")
    exit(1)

# Filter out players who barely played
if 'snap_pct' in week_df.columns:
    week_df = week_df[week_df['snap_pct'] >= args.min_snaps]

print(f"\n{len(week_df)} {POSITION}s found for {args.season} Week {args.week}")

# ── Predict ────────────────────────────────────────────────────
avail_features = [f for f in features if f in week_df.columns]
X_imp  = imputer.transform(week_df[avail_features])
preds  = model.predict(X_imp).clip(min=0)   # floor at 0 — no negative fantasy points

week_df = week_df.copy()
week_df['predicted'] = preds.round(1)

# ── Accuracy (only where we have actuals) ─────────────────────
has_actual = week_df['fantasy_points_ppr'].notna()
scored     = week_df[has_actual].copy()

if scored.empty:
    print("No actual scores available yet for this week — showing predictions only.\n")
    results = week_df[['player_display_name', 'recent_team', 'predicted']].copy()
    results = results.sort_values('predicted', ascending=False)
    if args.top:
        results = results.head(args.top)
    print(results.to_string(index=False))
    exit(0)

scored['actual'] = scored['fantasy_points_ppr'].round(1)
scored['error']  = (scored['predicted'] - scored['actual']).round(1)
scored['abs_err']= scored['error'].abs()

# ── Overall stats ──────────────────────────────────────────────
mae    = mean_absolute_error(scored['actual'], scored['predicted'])
rmse   = root_mean_squared_error(scored['actual'], scored['predicted'])
r2     = 1 - np.sum((scored['actual'] - scored['predicted'])**2) / \
             np.sum((scored['actual'] - scored['actual'].mean())**2)

# How often were we within N points
within_3  = (scored['abs_err'] <= 3).mean()
within_5  = (scored['abs_err'] <= 5).mean()
within_10 = (scored['abs_err'] <= 10).mean()

# Rank accuracy — did we rank the players in the right order?
scored['pred_rank']   = scored['predicted'].rank(ascending=False).astype(int)
scored['actual_rank'] = scored['actual'].rank(ascending=False).astype(int)
rank_corr = scored['pred_rank'].corr(scored['actual_rank'], method='spearman')

# Boom/bust classification (>20 pts = boom, <5 pts = bust)
scored['actual_tier']    = pd.cut(scored['actual'],
                                  bins=[-np.inf, 5, 12, 20, np.inf],
                                  labels=['Bust (<5)', 'Low (5-12)', 'Mid (12-20)', 'Boom (20+)'])
scored['pred_tier']      = pd.cut(scored['predicted'],
                                  bins=[-np.inf, 5, 12, 20, np.inf],
                                  labels=['Bust (<5)', 'Low (5-12)', 'Mid (12-20)', 'Boom (20+)'])
tier_accuracy = (scored['actual_tier'] == scored['pred_tier']).mean()

# ── Print results table ────────────────────────────────────────
display = scored[[
    'player_display_name', 'recent_team',
    'predicted', 'actual', 'error', 'pred_rank', 'actual_rank'
]].sort_values('actual', ascending=False)

if args.top:
    display = display.head(args.top)

print(f"\n{'─'*75}")
print(f"  {POSITION} Predictions vs Actuals — {args.season} Week {args.week}")
print(f"{'─'*75}")
print(f"  {'Player':<25} {'Team':<6} {'Pred':>5} {'Actual':>7} {'Error':>6} {'P.Rank':>7} {'A.Rank':>7}")
print(f"  {'─'*25} {'─'*6} {'─'*5} {'─'*7} {'─'*6} {'─'*7} {'─'*7}")

for _, row in display.iterrows():
    flag = ' ★' if abs(row['error']) <= 2 else ('  ' if abs(row['error']) <= 5 else ' ✗')
    print(f"  {row['player_display_name']:<25} {row['recent_team']:<6} "
          f"{row['predicted']:>5.1f} {row['actual']:>7.1f} "
          f"{row['error']:>+6.1f} {int(row['pred_rank']):>7} {int(row['actual_rank']):>7}{flag}")

# ── Summary stats ──────────────────────────────────────────────
print(f"\n{'─'*75}")
print(f"  SUMMARY — {len(scored)} players scored")
print(f"{'─'*75}")
print(f"  MAE (avg pts off):        {mae:.2f} pts")
print(f"  RMSE:                     {rmse:.2f} pts")
print(f"  R²:                       {r2:.3f}")
print(f"  Within 3 pts:             {within_3:.1%}")
print(f"  Within 5 pts:             {within_5:.1%}")
print(f"  Within 10 pts:            {within_10:.1%}")
print(f"  Rank correlation:         {rank_corr:.3f}  (1.0 = perfect ordering)")
print(f"  Tier accuracy:            {tier_accuracy:.1%}  (Bust/Low/Mid/Boom)")

# Biggest misses
print(f"\n  Biggest misses:")
worst = scored.nlargest(3, 'abs_err')[['player_display_name', 'predicted', 'actual', 'error']]
for _, row in worst.iterrows():
    print(f"    {row['player_display_name']:<25} pred {row['predicted']:.1f}, "
          f"actual {row['actual']:.1f}  ({row['error']:+.1f})")

# Best calls
print(f"\n  Best predictions (★ = within 2 pts):")
best = scored.nsmallest(3, 'abs_err')[['player_display_name', 'predicted', 'actual', 'error']]
for _, row in best.iterrows():
    print(f"    {row['player_display_name']:<25} pred {row['predicted']:.1f}, "
          f"actual {row['actual']:.1f}  ({row['error']:+.1f})")

print(f"\n{'─'*75}\n")