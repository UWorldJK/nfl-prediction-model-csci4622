import pandas as pd
import numpy as np
import os

os.makedirs("data/processed", exist_ok=True)

weekly    = pd.read_parquet("data/raw/weekly_stats.parquet")
rosters   = pd.read_parquet("data/raw/rosters.parquet")
schedules = pd.read_parquet("data/raw/schedules.parquet")
snaps     = pd.read_parquet("data/raw/snap_counts.parquet")
ngs_recv  = pd.read_parquet("data/raw/ngs_receiving.parquet")
injuries  = pd.read_parquet("data/raw/injuries.parquet")

print("weekly_stats columns:", weekly.columns.tolist())

wr_weekly = weekly[weekly['position'] == 'WR'].copy()

team_col = 'recent_team' if 'recent_team' in wr_weekly.columns else 'team'
opp_col  = 'opponent_team' if 'opponent_team' in wr_weekly.columns else 'opponent'

def_allowed = (
    wr_weekly
    .groupby(['season', 'week', opp_col])[['targets', 'receiving_yards']]
    .sum()
    .reset_index()
    .rename(columns={
        opp_col:           'recent_team',
        'targets':         'def_wr_targets_allowed',
        'receiving_yards': 'def_wr_yards_allowed'
    })
    .sort_values(['season', 'recent_team', 'week'])
)

for col in ['def_wr_targets_allowed', 'def_wr_yards_allowed']:
    def_allowed[f'{col}_avg4'] = (
        def_allowed
        .groupby(['season', 'recent_team'])[col]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    )

def_allowed = def_allowed[[
    'season', 'week', 'recent_team',
    'def_wr_targets_allowed_avg4', 'def_wr_yards_allowed_avg4'
]]

rb_weekly = weekly[weekly['position'] == 'RB'].copy()
rb_def_allowed = (
    rb_weekly
    .groupby(['season', 'week', opp_col])[
        ['carries', 'rushing_yards', 'targets', 'fantasy_points_ppr']
    ]
    .sum()
    .reset_index()
    .rename(columns={
        opp_col:              'recent_team',
        'carries':            'def_rb_carries_allowed',
        'rushing_yards':      'def_rb_rush_yds_allowed',
        'targets':            'def_rb_targets_allowed',
        'fantasy_points_ppr': 'def_rb_fpts_allowed',
    })
    .sort_values(['season', 'recent_team', 'week'])
)

rb_def_cols = ['def_rb_carries_allowed', 'def_rb_rush_yds_allowed',
               'def_rb_targets_allowed', 'def_rb_fpts_allowed']
for col in rb_def_cols:
    rb_def_allowed[f'{col}_avg4'] = (
        rb_def_allowed
        .groupby(['season', 'recent_team'])[col]
        .transform(lambda x: x.shift(1).rolling(4, min_periods=1).mean())
    )

rb_def_allowed = rb_def_allowed[
    ['season', 'week', 'recent_team'] + [f'{c}_avg4' for c in rb_def_cols]
]

qb_raw = weekly[weekly['position'] == 'QB'].copy()

qb_base_cols = ['season', 'week', 'player_id']
team_col_raw = 'recent_team' if 'recent_team' in qb_raw.columns else 'team'
qb_base_cols.append(team_col_raw)

qb_stat_options = [
    'completions', 'attempts', 'passing_yards',
    'passing_tds', 'passing_epa', 'dakota',
    'passer_rating', 'interceptions'
]
qb_stat_cols = [c for c in qb_stat_options if c in qb_raw.columns]
print("QB stat columns found:", qb_stat_cols)

qb_weekly = qb_raw[qb_base_cols + qb_stat_cols].copy()
qb_weekly = qb_weekly.sort_values(['player_id', 'season', 'week'])

if 'completions' in qb_weekly.columns and 'attempts' in qb_weekly.columns:
    qb_weekly['qb_comp_pct'] = (
        qb_weekly['completions'] / qb_weekly['attempts'].replace(0, np.nan)
    )
if 'passing_yards' in qb_weekly.columns and 'attempts' in qb_weekly.columns:
    qb_weekly['qb_ypa'] = (
        qb_weekly['passing_yards'] / qb_weekly['attempts'].replace(0, np.nan)
    )

qb_roll_candidates = ['qb_comp_pct', 'qb_ypa', 'passing_epa', 'dakota', 'passer_rating']
qb_roll_cols = [c for c in qb_roll_candidates if c in qb_weekly.columns]

for col in qb_roll_cols:
    qb_weekly[f'{col}_avg3'] = (
        qb_weekly.groupby('player_id')[col]
        .transform(lambda x: x.shift(1).ewm(span=3, adjust=False).mean())
    )

attempts_col = 'attempts' if 'attempts' in qb_weekly.columns else None
rolled_cols  = [f'{c}_avg3' for c in qb_roll_cols]
keep_cols    = ['season', 'week', team_col_raw] + rolled_cols

if attempts_col:
    qb_features = (
        qb_weekly.sort_values(attempts_col, ascending=False)
        .drop_duplicates(subset=['season', 'week', team_col_raw])
        [keep_cols]
        .rename(columns={team_col_raw: 'recent_team'})
    )
else:
    qb_features = (
        qb_weekly
        .drop_duplicates(subset=['season', 'week', team_col_raw])
        [keep_cols]
        .rename(columns={team_col_raw: 'recent_team'})
    )

print("NGS receiving columns:", ngs_recv.columns.tolist())

ngs_id_col = next(
    (c for c in ['player_id', 'player_gsis_id', 'gsis_id', 'nflverse_player_id']
     if c in ngs_recv.columns),
    None
)

if ngs_id_col is None:
    print("WARNING: No player ID column found in NGS receiving data — skipping NGS merge")
    ngs_clean = None
else:
    ngs_base = [ngs_id_col, 'season', 'week']
    optional_ngs = [
        'avg_intended_air_yards', 'avg_separation', 'avg_cushion',
        'catch_rate_above_expectation', 'avg_yac_above_expectation'
    ]
    ngs_base += [c for c in optional_ngs if c in ngs_recv.columns]
    ngs_clean = ngs_recv[ngs_base].copy().rename(columns={ngs_id_col: 'player_id'})
    print("NGS columns used:", ngs_base)

ngs_rush = pd.read_parquet("data/raw/ngs_rushing.parquet")
ngs_rush_map = {
    'efficiency':                           'ngs_rush_efficiency',
    'percent_attempts_gte_eight_defenders': 'ngs_stacked_box_pct',
    'avg_time_to_los':                      'ngs_time_to_los',
    'rush_yards_over_expected_per_att':     'ngs_ryoe_per_att',
}
ngs_rush_clean = (
    ngs_rush[ngs_rush['week'] > 0]
    [['player_gsis_id', 'season', 'week'] + list(ngs_rush_map)]
    .rename(columns={'player_gsis_id': 'player_id', **ngs_rush_map})
    .drop_duplicates(subset=['player_id', 'season', 'week'])
)

if 'player_id' in injuries.columns and 'week' in injuries.columns:
    inj_cols = ['player_id', 'week']
    if 'season' in injuries.columns:
        inj_cols.append('season')
    inj = (
        injuries[inj_cols]
        .drop_duplicates()
        .assign(was_injured=1)
    )
    inj['week'] = inj['week'] + 1
    if 'season' not in inj.columns:
        inj['season'] = None
else:
    inj = pd.DataFrame(columns=['player_id', 'season', 'week', 'was_injured'])

roster_id_col = 'gsis_id' if 'gsis_id' in rosters.columns else 'player_id'
rosters = rosters.rename(columns={roster_id_col: 'player_id'})
if 'birth_date' in rosters.columns:
    rosters['age'] = rosters['season'] - pd.to_datetime(rosters['birth_date']).dt.year
roster_clean = rosters.drop_duplicates(subset=['season', 'player_id'])

snap_team_col   = 'team'   if 'team'   in snaps.columns else snaps.columns[1]
snap_player_col = 'player' if 'player' in snaps.columns else 'player_display_name'
snap_pct_col    = 'offense_pct' if 'offense_pct' in snaps.columns else 'offense_snaps'

snaps_clean = snaps[['game_id', snap_team_col, snap_player_col, snap_pct_col]].copy()
snaps_clean.columns = ['game_id', 'recent_team', 'player_display_name', 'snap_pct']

home_games = (
    schedules[['season', 'week', 'home_team']]
    .rename(columns={'home_team': 'recent_team'})
    .assign(is_home=1)
)

sched = schedules.copy()
sched['is_dome'] = sched['roof'].isin(['dome', 'closed']).astype(int)
sched.loc[sched['is_dome'] == 1, 'wind'] = 0
shared_cols = ['game_id', 'total_line', 'div_game', 'is_dome', 'temp', 'wind']
home_ctx = sched[shared_cols].assign(
    recent_team=sched['home_team'],
    team_spread=sched['spread_line'],
    implied_team_total=(sched['total_line'] + sched['spread_line']) / 2,
    rest_days=sched['home_rest'],
)
away_ctx = sched[shared_cols].assign(
    recent_team=sched['away_team'],
    team_spread=-sched['spread_line'],
    implied_team_total=(sched['total_line'] - sched['spread_line']) / 2,
    rest_days=sched['away_rest'],
)
game_context = pd.concat([home_ctx, away_ctx], ignore_index=True)

df = weekly.copy()
if 'team' in df.columns and 'recent_team' not in df.columns:
    df = df.rename(columns={'team': 'recent_team'})

roster_keep = ['season', 'player_id'] + [
    c for c in ['age', 'years_exp'] if c in roster_clean.columns
]
df = df.merge(roster_clean[roster_keep], on=['season', 'player_id'], how='left')
df = df.merge(snaps_clean,
              on=['game_id', 'recent_team', 'player_display_name'],
              how='left', validate='many_to_one')
df = df.merge(ngs_clean,    on=['player_id', 'season', 'week'], how='left')
df = df.merge(home_games,   on=['season', 'week', 'recent_team'], how='left')
df = df.merge(game_context, on=['game_id', 'recent_team'], how='left', validate='many_to_one')
df = df.merge(def_allowed,  on=['season', 'week', 'recent_team'], how='left')
df = df.merge(rb_def_allowed, on=['season', 'week', 'recent_team'], how='left')
df = df.merge(ngs_rush_clean, on=['player_id', 'season', 'week'],   how='left')
df = df.merge(qb_features,  on=['season', 'week', 'recent_team'], how='left')
df = df.merge(inj,          on=['player_id', 'season', 'week'],   how='left')

df['is_home']     = df['is_home'].fillna(0)
df['was_injured'] = df['was_injured'].fillna(0)

assert not df.duplicated(['player_id', 'game_id']).any(), 'Duplicate player-games'

skill_positions = ['QB', 'RB', 'WR', 'TE']
df = df[df['position'].isin(skill_positions)]

if 'snap_pct' in df.columns:
    df = df[df['snap_pct'].notna()]

if 'targets' in df.columns:
    team_targets = df.groupby(['season', 'week', 'recent_team'])['targets'].transform('sum')
    df['target_share'] = df['targets'] / team_targets.replace(0, np.nan)

if 'air_yards' in df.columns:
    team_air = df.groupby(['season', 'week', 'recent_team'])['air_yards'].transform('sum')
    df['air_yards_share'] = df['air_yards'] / team_air.replace(0, np.nan)

if 'carries' in df.columns:
    team_carries = df.groupby(['season', 'week', 'recent_team'])['carries'].transform('sum')
    df['rush_share'] = df['carries'] / team_carries.replace(0, np.nan)

df = df.sort_values(['player_id', 'season', 'week'])

roll_cols = {
    'targets':            'target',
    'receptions':         'receptions',
    'snap_pct':           'snap_pct',
    'target_share':       'target_share',
    'air_yards_share':    'air_yards_share',
    'fantasy_points_ppr': 'fpts',
    'carries':             'carries',
    'rushing_yards':       'rush_yds',
    'rush_share':          'rush_share',
    'ngs_rush_efficiency': 'ngs_rush_efficiency',
    'ngs_stacked_box_pct': 'ngs_stacked_box_pct',
    'ngs_time_to_los':     'ngs_time_to_los',
    'ngs_ryoe_per_att':    'ngs_ryoe_per_att',
    'avg_intended_air_yards': 'ngs_intended_air_yds',
    'avg_separation':         'ngs_separation',
    'avg_cushion':            'ngs_cushion',
}

for src_col, prefix in roll_cols.items():
    if src_col not in df.columns:
        continue
    df[f'{prefix}_ewm3'] = (
        df.groupby('player_id')[src_col]
        .transform(lambda x: x.shift(1).ewm(span=3, adjust=False).mean())
    )
    df[f'{prefix}_ewm5'] = (
        df.groupby('player_id')[src_col]
        .transform(lambda x: x.shift(1).ewm(span=5, adjust=False).mean())
    )
    df[f'{prefix}_std3'] = (
        df.groupby('player_id')[src_col]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).std())
    )

df['missing_history'] = df['target_ewm3'].isna().astype(int)

for pos in skill_positions:
    pos_df = df[df['position'] == pos].copy()
    pos_df.to_parquet(f"data/processed/{pos.lower()}_data.parquet", index=False)
    print(f"{pos}: {len(pos_df)} player-games, {len(pos_df.columns)} columns")

df.to_parquet("data/processed/all_positions.parquet", index=False)
print(f"\nAll positions: {len(df)} rows")
