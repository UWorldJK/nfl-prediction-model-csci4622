# train.py
import pandas as pd
import numpy as np
import lightgbm as lgb
import pickle
import os
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.impute import SimpleImputer

POSITION = 'WR'
TARGET   = 'fantasy_points_ppr'

# ── Load data ──────────────────────────────────────────────────
df = pd.read_parquet(f"data/processed/{POSITION.lower()}_data.parquet")
df = df[df[TARGET].notna()].copy()

FEATURES = [
    'fpts_ewm3',              'fpts_ewm5',              'fpts_std3',
    'target_ewm3',            'target_ewm5',             'target_std3',
    'receptions_ewm3',        'receptions_ewm5',
    'snap_pct_ewm3',          'snap_pct_ewm5',
    'target_share_ewm3',      'target_share_ewm5',
    'air_yards_share_ewm3',   'air_yards_share_ewm5',
    'avg_intended_air_yards', 'avg_separation',
    'avg_cushion',            'catch_rate_above_expectation',
    'qb_comp_pct_avg3',       'qb_ypa_avg3',             'passing_epa_avg3',
    'def_wr_targets_allowed_avg4', 'def_wr_yards_allowed_avg4',
    'age', 'years_exp', 'is_home', 'week', 'was_injured', 'missing_history',
]
features = [f for f in FEATURES if f in df.columns]

print(f"Training on {len(df)} player-games | {len(features)} features")
print(f"Seasons in data: {sorted(df['season'].unique())}")

# ── Season-based split ─────────────────────────────────────────
test_seasons  = [df['season'].max(), df['season'].max() - 1]
train_seasons = [s for s in df['season'].unique() if s not in test_seasons]

print(f"\nTrain seasons: {sorted(train_seasons)}")
print(f"Test seasons:  {sorted(test_seasons)}")

train = df[df['season'].isin(train_seasons)]
test  = df[df['season'].isin(test_seasons)]

X_train, y_train = train[features], train[TARGET]
X_test,  y_test  = test[features],  test[TARGET]

imputer = SimpleImputer(strategy='median')
X_train_imp = imputer.fit_transform(X_train)
X_test_imp  = imputer.transform(X_test)

# ── Train ──────────────────────────────────────────────────────
print("\nTraining model...")
model = lgb.LGBMRegressor(
    objective='regression',
    n_estimators=600,
    learning_rate=0.04,
    num_leaves=40,
    min_child_samples=25,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)
model.fit(X_train_imp, y_train)

# ── Evaluate ───────────────────────────────────────────────────
preds = model.predict(X_test_imp)
mae   = mean_absolute_error(y_test, preds)
rmse  = root_mean_squared_error(y_test, preds)
r2    = 1 - np.sum((y_test.values - preds)**2) / np.sum((y_test.values - y_test.mean())**2)

print(f"\n── Results for {POSITION} ──────────────────────────────")
print(f"MAE:   {mae:.2f} pts   (avg points off per game)")
print(f"RMSE:  {rmse:.2f} pts")
print(f"R²:    {r2:.3f}       (1.0 = perfect, 0 = predicting the mean)")

# Per-season breakdown
test_copy = test.copy()
test_copy['pred']  = preds
test_copy['error'] = preds - test_copy[TARGET]

print("\nPer-season MAE:")
print(
    test_copy.groupby('season')['error']
    .apply(lambda x: np.abs(x).mean())
    .rename('MAE')
    .map(lambda x: f"{x:.2f} pts")
    .to_string()
)

# Feature importance
importance = (
    pd.DataFrame({'feature': features, 'importance': model.feature_importances_})
    .sort_values('importance', ascending=False)
)
print(f"\nTop 10 features:\n{importance.head(10).to_string(index=False)}")

# Sample predictions
sample     = test.head(10).copy()
sample_imp = imputer.transform(sample[features])
sample['predicted'] = model.predict(sample_imp).round(1)
sample['actual']    = sample[TARGET].round(1)
sample['error']     = (sample['predicted'] - sample['actual']).round(1)

print(f"\nSample predictions:")
print(sample[['player_display_name', 'season', 'week',
              'actual', 'predicted', 'error']].to_string(index=False))

# ── Save ───────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
with open(f"models/{POSITION.lower()}_model.pkl",   'wb') as f: pickle.dump(model,   f)
with open(f"models/{POSITION.lower()}_imputer.pkl", 'wb') as f: pickle.dump(imputer, f)
pd.to_pickle(features, f"models/{POSITION.lower()}_features.pkl")
print(f"\nModel saved.")