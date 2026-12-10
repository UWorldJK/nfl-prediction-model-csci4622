import argparse
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

TARGET = "fantasy_points_ppr"

COMMON_FEATURES = [
    "fpts_ewm3", "fpts_ewm5", "fpts_std3",
    "snap_pct_ewm3", "snap_pct_ewm5",
    "qb_comp_pct_avg3", "qb_ypa_avg3", "passing_epa_avg3",
    "age", "years_exp", "is_home", "week", "was_injured", "missing_history",
    "implied_team_total", "team_spread", "total_line", "rest_days",
    "is_dome", "wind", "temp", "div_game",
]

FEATURES = {
    "WR": COMMON_FEATURES + [
        "target_ewm3", "target_ewm5", "target_std3",
        "receptions_ewm3", "receptions_ewm5",
        "target_share_ewm3", "target_share_ewm5",
        "air_yards_share_ewm3", "air_yards_share_ewm5",
        "ngs_intended_air_yds_ewm3", "ngs_separation_ewm3", "ngs_cushion_ewm3",
        "def_wr_targets_allowed_avg4", "def_wr_yards_allowed_avg4",
    ],
    "RB": COMMON_FEATURES + [
        "carries_ewm3", "carries_ewm5", "carries_std3",
        "rush_yds_ewm3", "rush_yds_ewm5",
        "rush_share_ewm3", "rush_share_ewm5",
        "target_ewm3", "target_ewm5",
        "receptions_ewm3", "receptions_ewm5",
        "target_share_ewm3", "target_share_ewm5",
        "ngs_rush_efficiency_ewm3", "ngs_stacked_box_pct_ewm3",
        "ngs_time_to_los_ewm3", "ngs_ryoe_per_att_ewm3",
        "def_rb_carries_allowed_avg4", "def_rb_rush_yds_allowed_avg4",
        "def_rb_targets_allowed_avg4", "def_rb_fpts_allowed_avg4",
    ],
}

PARAMS = dict(
    n_estimators=600,
    learning_rate=0.04,
    num_leaves=40,
    min_child_samples=25,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)
QUANTILES = {"lower": 0.15, "upper": 0.85}

parser = argparse.ArgumentParser()
parser.add_argument("--position", type=str.upper, choices=list(FEATURES), default="WR")
args = parser.parse_args()
POSITION = args.position

df = pd.read_parquet(f"data/processed/{POSITION.lower()}_data.parquet")
df = df[df[TARGET].notna()].copy()

features = [f for f in FEATURES[POSITION] if f in df.columns]

print(f"Training {POSITION} on {len(df)} player-games | {len(features)} features")
print(f"Seasons in data: {sorted(df['season'].unique())}")

test_seasons = [df["season"].max(), df["season"].max() - 1]
train_seasons = [s for s in df["season"].unique() if s not in test_seasons]

print(f"\nTrain seasons: {sorted(train_seasons)}")
print(f"Test seasons:  {sorted(test_seasons)}")

train = df[df["season"].isin(train_seasons)]
test = df[df["season"].isin(test_seasons)]

X_train, y_train = train[features], train[TARGET]
X_test, y_test = test[features], test[TARGET]

imputer = SimpleImputer(strategy="median")
X_train_imp = imputer.fit_transform(X_train)
X_test_imp = imputer.transform(X_test)

print("\nTraining model...")
model = lgb.LGBMRegressor(objective="regression", **PARAMS)
model.fit(X_train_imp, y_train)

quantile_models = {}
for name, alpha in QUANTILES.items():
    qm = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **PARAMS)
    qm.fit(X_train_imp, y_train)
    quantile_models[name] = qm

preds = model.predict(X_test_imp)
mae = mean_absolute_error(y_test, preds)
rmse = root_mean_squared_error(y_test, preds)
r2 = 1 - np.sum((y_test.values - preds) ** 2) / np.sum((y_test.values - y_test.mean()) ** 2)

lower = quantile_models["lower"].predict(X_test_imp)
upper = quantile_models["upper"].predict(X_test_imp)
coverage = ((y_test.values >= lower) & (y_test.values <= upper)).mean()

print(f"\n── Results for {POSITION} ──────────────────────────────")
print(f"MAE:   {mae:.2f} pts   (avg points off per game)")
print(f"RMSE:  {rmse:.2f} pts")
print(f"R²:    {r2:.3f}       (1.0 = perfect, 0 = predicting the mean)")
print(f"70% interval coverage: {coverage:.1%}")

test_copy = test.copy()
test_copy["pred"] = preds
test_copy["error"] = preds - test_copy[TARGET]

print("\nPer-season MAE:")
print(
    test_copy.groupby("season")["error"]
    .apply(lambda x: np.abs(x).mean())
    .rename("MAE")
    .map(lambda x: f"{x:.2f} pts")
    .to_string()
)

importance = pd.DataFrame(
    {"feature": features, "importance": model.feature_importances_}
).sort_values("importance", ascending=False)
print(f"\nTop 10 features:\n{importance.head(10).to_string(index=False)}")

sample = test.head(10).copy()
sample_imp = imputer.transform(sample[features])
sample["predicted"] = model.predict(sample_imp).round(1)
sample["actual"] = sample[TARGET].round(1)
sample["error"] = (sample["predicted"] - sample["actual"]).round(1)

print("\nSample predictions:")
print(
    sample[["player_display_name", "season", "week", "actual", "predicted", "error"]]
    .to_string(index=False)
)

os.makedirs("models", exist_ok=True)
prefix = f"models/{POSITION.lower()}"
with open(f"{prefix}_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open(f"{prefix}_imputer.pkl", "wb") as f:
    pickle.dump(imputer, f)
for name, qm in quantile_models.items():
    with open(f"{prefix}_{name}.pkl", "wb") as f:
        pickle.dump(qm, f)
pd.to_pickle(features, f"{prefix}_features.pkl")
print("\nModel saved.")
