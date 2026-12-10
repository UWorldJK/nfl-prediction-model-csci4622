import os
import pickle
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

TARGET = "fantasy_points_ppr"
POSITIONS = ["WR", "RB"]
COLORS = {"WR": "#2a78d6", "RB": "#eb6834"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
OUT = "figures"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "legend.labelcolor": INK,
    "font.size": 10,
    "figure.dpi": 150,
})


def load(position):
    p = position.lower()
    with open(f"models/{p}_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"models/{p}_imputer.pkl", "rb") as f:
        imputer = pickle.load(f)
    quantiles = {}
    for name in ["lower", "upper"]:
        path = f"models/{p}_{name}.pkl"
        if os.path.exists(path):
            with open(path, "rb") as f:
                quantiles[name] = pickle.load(f)
    features = pd.read_pickle(f"models/{p}_features.pkl")
    df = pd.read_parquet(f"data/processed/{p}_data.parquet")
    df = df[df[TARGET].notna()].copy()
    test_seasons = [df["season"].max(), df["season"].max() - 1]
    test = df[df["season"].isin(test_seasons)].copy()
    X = imputer.transform(test[features])
    test["pred"] = model.predict(X).clip(min=0)
    for name, qm in quantiles.items():
        test[name] = qm.predict(X)
    test["error"] = test["pred"] - test[TARGET]
    test["abs_err"] = test["error"].abs()
    gain = model.booster_.feature_importance(importance_type="gain")
    importance = pd.Series(gain / gain.sum(), index=features).sort_values()
    return test, importance


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {OUT}/{name}")


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=INK)


os.makedirs(OUT, exist_ok=True)
data = {}
importances = {}
for pos in POSITIONS:
    data[pos], importances[pos] = load(pos)

seasons = sorted(data[POSITIONS[0]]["season"].unique())
season_span = f"{seasons[0]}–{seasons[-1]}"

metrics = pd.DataFrame({
    pos: {
        "MAE": mean_absolute_error(d[TARGET], d["pred"]),
        "RMSE": root_mean_squared_error(d[TARGET], d["pred"]),
        "R²": r2(d[TARGET].values, d["pred"].values),
        "Baseline MAE": mean_absolute_error(d[TARGET], d["fpts_ewm5"].fillna(d[TARGET].median())),
        "n": len(d),
    }
    for pos, d in data.items()
}).T
metrics.to_csv(os.path.join(OUT, "metrics.csv"))
print(metrics.round(3).to_string())

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, metric, fmt in zip(axes, ["MAE", "RMSE", "R²"], ["{:.2f}", "{:.2f}", "{:.3f}"]):
    bars = ax.bar(POSITIONS, metrics.loc[POSITIONS, metric], width=0.55,
                  color=[COLORS[p] for p in POSITIONS])
    label_bars(ax, bars, fmt)
    ax.set_title(metric if metric == "R²" else f"{metric} (pts)")
    ax.set_ylim(0, metrics[metric].max() * 1.2)
    ax.grid(axis="x", visible=False)
fig.suptitle(f"Holdout accuracy, {season_span} seasons", color=INK, fontweight="semibold")
save(fig, "01_headline_metrics.png")

fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(POSITIONS))
w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, metrics.loc[POSITIONS, "Baseline MAE"], w, color="#b9b8b2",
            label="Baseline: player's 5-game EWM")
b2 = ax.bar(x + w / 2 + 0.01, metrics.loc[POSITIONS, "MAE"], w,
            color=[COLORS[p] for p in POSITIONS], label="LightGBM model")
label_bars(ax, b1, "{:.2f}")
label_bars(ax, b2, "{:.2f}")
ax.set_xticks(x, POSITIONS)
ax.set_ylabel("MAE (pts)")
ax.set_ylim(0, metrics["Baseline MAE"].max() * 1.2)
ax.set_title("Model vs. naive recent-average baseline")
ax.legend(loc="upper right")
ax.grid(axis="x", visible=False)
save(fig, "02_model_vs_baseline.png")

lim = max(d[TARGET].quantile(0.995) for d in data.values())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, pos in zip(axes, POSITIONS):
    d = data[pos]
    ax.scatter(d["pred"], d[TARGET], s=9, alpha=0.25, color=COLORS[pos], linewidths=0)
    ax.plot([0, lim], [0, lim], color=INK_2, lw=1.2, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title(f"{pos}  (R² = {metrics.loc[pos, 'R²']:.3f})")
    ax.set_xlabel("Predicted PPR points")
axes[0].set_ylabel("Actual PPR points")
fig.suptitle("Predicted vs. actual (dashed = perfect prediction)", color=INK, fontweight="semibold")
save(fig, "03_pred_vs_actual.png")

fig, ax = plt.subplots(figsize=(8, 4.2))
bins = np.arange(-35, 25, 1)
for pos in POSITIONS:
    ax.hist(data[pos]["error"], bins=bins, density=True, histtype="step", lw=2,
            color=COLORS[pos], label=f"{pos}  (median {data[pos]['error'].median():+.1f})")
ax.axvline(0, color=INK_2, lw=1, ls="--")
ax.set_xlabel("Prediction error (predicted − actual, pts)")
ax.set_ylabel("Density")
ax.set_title("Residual distribution")
ax.legend()
save(fig, "04_residual_distribution.png")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
thresholds = np.linspace(0, 15, 151)
for pos in POSITIONS:
    share = [(data[pos]["abs_err"] <= t).mean() for t in thresholds]
    ax.plot(thresholds, share, lw=2, color=COLORS[pos], label=pos)
    s5 = (data[pos]["abs_err"] <= 5).mean()
    ax.annotate(f"{pos}: {s5:.0%} within 5", (5, s5), xytext=(8, -14 if pos == "RB" else 6),
                textcoords="offset points", fontsize=9, color=INK)
    ax.plot([5], [s5], "o", ms=6, color=COLORS[pos], mec=SURFACE, mew=2)
ax.set_xlabel("Absolute error threshold (pts)")
ax.set_ylabel("Share of player-games")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_ylim(0, 1)
ax.set_title("How often predictions land within N points")
ax.legend(loc="lower right")
save(fig, "05_within_n_points.png")

tiers = [-np.inf, 5, 12, 20, np.inf]
tier_labels = ["Bust (<5)", "Low (5–12)", "Mid (12–20)", "Boom (20+)"]
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(tier_labels))
for i, pos in enumerate(POSITIONS):
    d = data[pos]
    t = pd.cut(d[TARGET], bins=tiers, labels=tier_labels)
    mae_by_tier = d.groupby(t, observed=False)["abs_err"].mean()
    bars = ax.bar(x + (i - 0.5) * 0.38 + (0.01 if i else -0.01), mae_by_tier.values, 0.38,
                  color=COLORS[pos], label=pos)
    label_bars(ax, bars, "{:.1f}")
ax.set_xticks(x, tier_labels)
ax.set_xlabel("Actual outcome tier")
ax.set_ylabel("MAE (pts)")
ax.set_title("Error grows with outcome: the model under-calls big games")
ax.legend()
ax.grid(axis="x", visible=False)
save(fig, "06_error_by_tier.png")

fig, ax = plt.subplots(figsize=(7, 4.6))
for pos in POSITIONS:
    d = data[pos].copy()
    d["bin"] = pd.qcut(d["pred"], 10, duplicates="drop")
    cal = d.groupby("bin", observed=True).agg(pred=("pred", "mean"), actual=(TARGET, "mean"))
    ax.plot(cal["pred"], cal["actual"], "-o", lw=2, ms=6, color=COLORS[pos], mec=SURFACE,
            mew=1.5, label=pos)
top = max(ax.get_xlim()[1], ax.get_ylim()[1])
ax.plot([0, top], [0, top], color=INK_2, lw=1, ls="--")
ax.set_xlabel("Mean predicted points (decile)")
ax.set_ylabel("Mean actual points")
ax.set_title("Calibration by prediction decile")
ax.legend()
save(fig, "07_calibration.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
for ax, pos in zip(axes, POSITIONS):
    imp = importances[pos].tail(12)
    ax.barh(imp.index, imp.values, color=COLORS[pos], height=0.65)
    ax.set_title(f"{pos}: top 12 features (share of total gain)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=9)
save(fig, "08_feature_importance.png")

fig, ax = plt.subplots(figsize=(10, 4.2))
for pos in POSITIONS:
    d = data[pos][data[pos]["season_type"] == "REG"]
    wk = d.groupby(["season", "week"])["abs_err"].mean().reset_index()
    wk["idx"] = np.arange(len(wk))
    ax.plot(wk["idx"], wk["abs_err"], lw=2, color=COLORS[pos], label=pos)
    boundary = wk.index[wk["season"] != wk["season"].iloc[0]][0]
ax.axvline(boundary - 0.5, color=INK_2, lw=1, ls=":")
ax.text(boundary - 1, ax.get_ylim()[1] * 0.97, f"{seasons[0]} ◂", ha="right", va="top", color=INK_2, fontsize=9)
ax.text(boundary, ax.get_ylim()[1] * 0.97, f"▸ {seasons[-1]}", ha="left", va="top", color=INK_2, fontsize=9)
ax.set_xlabel(f"Regular-season week ({seasons[0]} then {seasons[-1]})")
ax.set_ylabel("MAE (pts)")
ax.set_title("Weekly MAE across the holdout seasons")
ax.legend(loc="upper right", ncols=2)
save(fig, "09_weekly_mae.png")

fig, ax = plt.subplots(figsize=(7, 4.2))
rank = {}
for pos in POSITIONS:
    d = data[pos]
    rank[pos] = (
        d.groupby(["season", "week"])
        .apply(lambda g: g["pred"].corr(g[TARGET], method="spearman"))
        .dropna()
    )
bp = ax.boxplot([rank[p] for p in POSITIONS], tick_labels=POSITIONS, widths=0.45,
                patch_artist=True, medianprops=dict(color=INK, lw=1.5),
                whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2),
                flierprops=dict(marker="o", ms=4, mfc=INK_2, mec="none", alpha=0.5))
for patch, pos in zip(bp["boxes"], POSITIONS):
    patch.set_facecolor(COLORS[pos])
    patch.set_alpha(0.85)
    patch.set_edgecolor(SURFACE)
for i, pos in enumerate(POSITIONS, 1):
    ax.annotate(f"median {rank[pos].median():.2f}", (i, rank[pos].median()), xytext=(34, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
ax.set_ylabel("Spearman ρ (predicted vs. actual)")
ax.set_title("Weekly ranking quality")
ax.grid(axis="x", visible=False)
save(fig, "10_weekly_rank_correlation.png")

if all({"lower", "upper"} <= set(data[p].columns) for p in POSITIONS):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    cov = [((data[p][TARGET] >= data[p]["lower"]) & (data[p][TARGET] <= data[p]["upper"])).mean()
           for p in POSITIONS]
    bars = ax.bar(POSITIONS, cov, width=0.55, color=[COLORS[p] for p in POSITIONS])
    label_bars(ax, bars, "{:.1%}")
    ax.axhline(0.70, color=INK_2, lw=1, ls="--")
    ax.text(1.32, 0.71, "nominal 70%", ha="right", va="bottom", fontsize=9, color=INK_2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1)
    ax.set_title("15th–85th quantile interval coverage")
    ax.grid(axis="x", visible=False)
    save(fig, "11_interval_coverage.png")
