"""
XGBoost ML model for March Madness win probability prediction.

Replicates the approach from the 2025 Kaggle winning solution:
- Features: seeds, season box score averages, Elo ratings, GLM quality coefficients
- XGBoost regression on point differential
- Spline conversion from margin to win probability
- Leave-one-season-out CV across all historical tournament seasons

Returns a 68x68 pairwise win probability matrix for 2026 tournament teams.
"""

import os
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb
import statsmodels.api as sm
from scipy.interpolate import UnivariateSpline

DATA_DIR = "data"
CACHE_FILE = "data/xgboost_cache.pkl"

# XGBoost hyperparameters (from winning solution)
XGB_PARAMS = {
    "objective": "reg:squarederror",
    "booster": "gbtree",
    "eta": 0.0093,
    "subsample": 0.6,
    "colsample_bynode": 0.8,
    "num_parallel_tree": 2,
    "min_child_weight": 4,
    "max_depth": 4,
    "tree_method": "hist",
    "grow_policy": "lossguide",
    "max_bin": 38,
}
NUM_ROUNDS = 704
SPLINE_CLIP = 25
MIN_SEASON = 2003

# Features used by the model
FEATURES = [
    "T1_seed", "T2_seed", "Seed_diff",
    # Season averages
    "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR",
    "T1_avg_Blk", "T1_avg_PF",
    "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF",
    "T1_avg_PointDiff",
    "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR",
    "T2_avg_Blk", "T2_avg_PF",
    "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF",
    "T2_avg_PointDiff",
    # Elo
    "T1_elo", "T2_elo", "elo_diff",
    # GLM quality
    "T1_quality", "T2_quality",
]

# Box score columns for season averages
BOXCOLS = [
    "T1_Score", "T1_FGM", "T1_FGA", "T1_FGM3", "T1_FGA3", "T1_FTM", "T1_FTA",
    "T1_OR", "T1_DR", "T1_Ast", "T1_TO", "T1_Stl", "T1_Blk", "T1_PF",
    "T2_Score", "T2_FGM", "T2_FGA", "T2_FGM3", "T2_FGA3", "T2_FTM", "T2_FTA",
    "T2_OR", "T2_DR", "T2_Ast", "T2_TO", "T2_Stl", "T2_Blk", "T2_PF",
    "PointDiff",
]


def _prepare_data(df):
    """Double the dataset with swapped team positions, compute point diff."""
    df = df[["Season", "DayNum", "LTeamID", "LScore", "WTeamID", "WScore", "NumOT",
             "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR",
             "LAst", "LTO", "LStl", "LBlk", "LPF",
             "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR",
             "WAst", "WTO", "WStl", "WBlk", "WPF"]].copy()

    # Overtime adjustment
    adjot = (40 + 5 * df["NumOT"]) / 40
    adjcols = ["LScore", "WScore",
               "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR",
               "LAst", "LTO", "LStl", "LBlk", "LPF",
               "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR",
               "WAst", "WTO", "WStl", "WBlk", "WPF"]
    for col in adjcols:
        df[col] = df[col] / adjot

    dfswap = df.copy()
    df.columns = [x.replace("W", "T1_").replace("L", "T2_") for x in df.columns]
    dfswap.columns = [x.replace("L", "T1_").replace("W", "T2_") for x in dfswap.columns]
    output = pd.concat([df, dfswap]).reset_index(drop=True)
    output["PointDiff"] = output["T1_Score"] - output["T2_Score"]
    output["win"] = (output["PointDiff"] > 0).astype(int)
    return output


def _compute_season_averages(regular_data):
    """Compute per-team season averages of box score stats."""
    ss = regular_data.groupby(["Season", "T1_TeamID"])[BOXCOLS].agg("mean").reset_index()

    ss_T1 = ss.copy()
    ss_T1.columns = ["T1_avg_" + x.replace("T1_", "").replace("T2_", "opponent_")
                      for x in ss_T1.columns]
    ss_T1 = ss_T1.rename({"T1_avg_Season": "Season", "T1_avg_TeamID": "T1_TeamID"}, axis=1)

    ss_T2 = ss.copy()
    ss_T2.columns = ["T2_avg_" + x.replace("T1_", "").replace("T2_", "opponent_")
                      for x in ss_T2.columns]
    ss_T2 = ss_T2.rename({"T2_avg_Season": "Season", "T2_avg_TeamID": "T2_TeamID"}, axis=1)

    return ss_T1, ss_T2


def _compute_elo(regular_data, seasons):
    """Compute end-of-season Elo ratings from regular season results."""
    base_elo = 1000
    elo_width = 400
    k_factor = 100

    def expected_result(elo_a, elo_b):
        return 1.0 / (1 + 10 ** ((elo_b - elo_a) / elo_width))

    elos = []
    for season in sorted(seasons):
        ss = regular_data.loc[regular_data["Season"] == season]
        ss = ss.loc[ss["win"] == 1].reset_index(drop=True)
        teams = set(ss["T1_TeamID"]) | set(ss["T2_TeamID"])
        elo = dict(zip(teams, [base_elo] * len(teams)))
        for i in range(ss.shape[0]):
            w_team = ss.loc[i, "T1_TeamID"]
            l_team = ss.loc[i, "T2_TeamID"]
            w_elo, l_elo = elo[w_team], elo[l_team]
            expected_win = expected_result(w_elo, l_elo)
            change = k_factor * (1 - expected_win)
            elo[w_team] = w_elo + change
            elo[l_team] = l_elo - change
        elo_df = pd.DataFrame.from_dict(elo, orient="index").reset_index()
        elo_df = elo_df.rename({"index": "TeamID", 0: "elo"}, axis=1)
        elo_df["Season"] = season
        elos.append(elo_df)

    elos = pd.concat(elos)
    elos_T1 = elos.copy().rename({"TeamID": "T1_TeamID", "elo": "T1_elo"}, axis=1)
    elos_T2 = elos.copy().rename({"TeamID": "T2_TeamID", "elo": "T2_elo"}, axis=1)
    return elos_T1, elos_T2


def _compute_glm_quality(regular_data, seeds):
    """Compute GLM team quality coefficients per season."""
    # Identify tourney-caliber teams
    seeds_T1 = seeds[["Season", "TeamID"]].copy()
    seeds_T1.columns = ["Season", "T1_TeamID"]
    seeds_T1["ST1"] = seeds_T1.apply(
        lambda t: str(int(t["Season"])) + "/" + str(int(t["T1_TeamID"])), axis=1)

    seeds_T2 = seeds[["Season", "TeamID"]].copy()
    seeds_T2.columns = ["Season", "T2_TeamID"]
    seeds_T2["ST2"] = seeds_T2.apply(
        lambda t: str(int(t["Season"])) + "/" + str(int(t["T2_TeamID"])), axis=1)

    regular_data = regular_data.copy()
    regular_data["ST1"] = regular_data.apply(
        lambda t: str(int(t["Season"])) + "/" + str(int(t["T1_TeamID"])), axis=1)
    regular_data["ST2"] = regular_data.apply(
        lambda t: str(int(t["Season"])) + "/" + str(int(t["T2_TeamID"])), axis=1)

    st = set(seeds_T1["ST1"]) | set(seeds_T2["ST2"])
    # Add non-tourney teams that beat tourney teams
    st = st | set(regular_data.loc[
        (regular_data["T1_Score"] > regular_data["T2_Score"]) &
        (regular_data["ST2"].isin(st)), "ST1"])

    dt = regular_data.loc[regular_data["ST1"].isin(st) | regular_data["ST2"].isin(st)].copy()
    dt["T1_TeamID"] = dt["T1_TeamID"].astype(str)
    dt["T2_TeamID"] = dt["T2_TeamID"].astype(str)
    dt.loc[~dt["ST1"].isin(st), "T1_TeamID"] = "0000"
    dt.loc[~dt["ST2"].isin(st), "T2_TeamID"] = "0000"

    glm_quality = []
    seasons = sorted(set(seeds["Season"]))
    for s in seasons:
        if s < MIN_SEASON:
            continue
        season_data = dt.loc[dt["Season"] == s]
        if len(season_data) == 0:
            continue
        try:
            formula = "PointDiff~-1+T1_TeamID+T2_TeamID"
            glm = sm.GLM.from_formula(
                formula=formula,
                data=season_data,
                family=sm.families.Gaussian(),
            ).fit()
            quality = pd.DataFrame(glm.params).reset_index()
            quality.columns = ["TeamID", "quality"]
            quality["Season"] = s
            quality = quality.loc[quality.TeamID.str.contains("T1_")].reset_index(drop=True)
            quality["TeamID"] = quality["TeamID"].apply(lambda x: x[10:14]).astype(int)
            glm_quality.append(quality)
        except Exception as e:
            print(f"  [glm_quality] Warning: season {s} failed: {e}")

    glm_quality = pd.concat(glm_quality).reset_index(drop=True)
    glm_T1 = glm_quality.copy()
    glm_T2 = glm_quality.copy()
    glm_T1.columns = ["T1_TeamID", "T1_quality", "Season"]
    glm_T2.columns = ["T2_TeamID", "T2_quality", "Season"]
    return glm_T1, glm_T2


def _train_models(regular_data, tourney_data, seeds):
    """
    Build features, train XGBoost (LOO), fit spline.
    Returns a cache dict with all objects needed for 2026 prediction.
    """
    # Seeds
    seeds_T1 = seeds[["Season", "TeamID", "seed"]].copy()
    seeds_T2 = seeds[["Season", "TeamID", "seed"]].copy()
    seeds_T1.columns = ["Season", "T1_TeamID", "T1_seed"]
    seeds_T2.columns = ["Season", "T2_TeamID", "T2_seed"]

    tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]

    # Season averages
    print("  Computing season averages...")
    ss_T1, ss_T2 = _compute_season_averages(regular_data)
    tourney_data = pd.merge(tourney_data, ss_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, ss_T2, on=["Season", "T2_TeamID"], how="left")

    # Elo ratings
    print("  Computing Elo ratings...")
    seasons = sorted(set(seeds["Season"]))
    elos_T1, elos_T2 = _compute_elo(regular_data, seasons)
    tourney_data = pd.merge(tourney_data, elos_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, elos_T2, on=["Season", "T2_TeamID"], how="left")
    tourney_data["elo_diff"] = tourney_data["T1_elo"] - tourney_data["T2_elo"]

    # GLM quality
    print("  Computing GLM quality coefficients...")
    glm_T1, glm_T2 = _compute_glm_quality(regular_data, seeds)
    tourney_data = pd.merge(tourney_data, glm_T1, on=["Season", "T1_TeamID"], how="left")
    tourney_data = pd.merge(tourney_data, glm_T2, on=["Season", "T2_TeamID"], how="left")

    # Drop rows with missing features
    tourney_data = tourney_data.dropna(subset=FEATURES)

    # Train models (leave-one-season-out)
    print(f"  Training XGBoost ({len(set(tourney_data.Season))} LOO folds)...")
    models = {}
    oof_preds = []
    oof_targets = []

    for oof_season in sorted(set(tourney_data.Season)):
        x_train = tourney_data.loc[tourney_data["Season"] != oof_season, FEATURES].values
        y_train = tourney_data.loc[tourney_data["Season"] != oof_season, "PointDiff"].values
        x_val = tourney_data.loc[tourney_data["Season"] == oof_season, FEATURES].values
        y_val = tourney_data.loc[tourney_data["Season"] == oof_season, "PointDiff"].values

        dtrain = xgb.DMatrix(x_train, label=y_train)
        dval = xgb.DMatrix(x_val, label=y_val)
        models[oof_season] = xgb.train(
            params=XGB_PARAMS,
            dtrain=dtrain,
            num_boost_round=NUM_ROUNDS,
        )
        preds = models[oof_season].predict(dval)
        oof_preds += list(preds)
        oof_targets += list(y_val)

    # Fit spline (margin -> probability)
    print("  Fitting margin-to-probability spline...")
    dat = sorted(zip(oof_preds, np.array(oof_targets) > 0), key=lambda x: x[0])
    pred_sorted, label_sorted = zip(*dat)
    spline_model = UnivariateSpline(
        np.clip(pred_sorted, -SPLINE_CLIP, SPLINE_CLIP), label_sorted, k=5
    )

    return {
        "models": models,
        "spline_model": spline_model,
        "ss_T1": ss_T1, "ss_T2": ss_T2,
        "elos_T1": elos_T1, "elos_T2": elos_T2,
        "glm_T1": glm_T1, "glm_T2": glm_T2,
        "seeds_T1": seeds_T1, "seeds_T2": seeds_T2,
    }


def build_xgboost_matrix(data):
    """
    Build a pairwise win probability matrix using an XGBoost model.

    Parameters
    ----------
    data : dict
        The data dict from load_data() in main.py. Must contain keys:
        'seeds', 'teams', 'results' plus we load detailed results here.

    Returns
    -------
    pd.DataFrame with columns: TeamID_A, TeamID_B, P_A_beats_B
    """
    print("\n[xgboost_model] Building XGBoost probability matrix...")

    # Load detailed results (not in main.py's load_data)
    regular_results = pd.read_csv(f"{DATA_DIR}/MRegularSeasonDetailedResults.csv")
    tourney_results = pd.read_csv(f"{DATA_DIR}/MNCAATourneyDetailedResults.csv")
    seeds = data["seeds"].copy()

    regular_results = regular_results.loc[regular_results["Season"] >= MIN_SEASON]
    tourney_results = tourney_results.loc[tourney_results["Season"] >= MIN_SEASON]
    seeds = seeds.loc[seeds["Season"] >= MIN_SEASON]

    # Extract numeric seed
    seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))

    if os.path.exists(CACHE_FILE):
        print("  [xgboost_model] Loading from cache (delete data/xgboost_cache.pkl to retrain)...")
        with open(CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
    else:
        print("  Preparing data...")
        regular_data = _prepare_data(regular_results)
        tourney_data = _prepare_data(tourney_results)
        tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win"]]

        cache = _train_models(regular_data, tourney_data, seeds)

        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)
        print("  [xgboost_model] Model cached to data/xgboost_cache.pkl")

    models = cache["models"]
    spline_model = cache["spline_model"]
    ss_T1, ss_T2 = cache["ss_T1"], cache["ss_T2"]
    elos_T1, elos_T2 = cache["elos_T1"], cache["elos_T2"]
    glm_T1, glm_T2 = cache["glm_T1"], cache["glm_T2"]
    seeds_T1, seeds_T2 = cache["seeds_T1"], cache["seeds_T2"]

    # --- Generate 2026 predictions ---
    print("  Generating 2026 matchup predictions...")
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026]
    tourney_teams = sorted(seeds_2026["TeamID"].unique())

    # Build feature dataframe for all pairwise matchups
    pairs = []
    for i, t1 in enumerate(tourney_teams):
        for j, t2 in enumerate(tourney_teams):
            if t1 < t2:
                pairs.append({"Season": 2026, "T1_TeamID": t1, "T2_TeamID": t2})
    X = pd.DataFrame(pairs)

    # Merge features
    X = pd.merge(X, seeds_T1, on=["Season", "T1_TeamID"], how="left")
    X = pd.merge(X, seeds_T2, on=["Season", "T2_TeamID"], how="left")
    X["Seed_diff"] = X["T2_seed"] - X["T1_seed"]
    X = pd.merge(X, ss_T1, on=["Season", "T1_TeamID"], how="left")
    X = pd.merge(X, ss_T2, on=["Season", "T2_TeamID"], how="left")
    X = pd.merge(X, elos_T1, on=["Season", "T1_TeamID"], how="left")
    X = pd.merge(X, elos_T2, on=["Season", "T2_TeamID"], how="left")
    X["elo_diff"] = X["T1_elo"] - X["T2_elo"]
    X = pd.merge(X, glm_T1, on=["Season", "T1_TeamID"], how="left")
    X = pd.merge(X, glm_T2, on=["Season", "T2_TeamID"], how="left")

    # Fill missing features with 0 (some teams may lack quality scores)
    X[FEATURES] = X[FEATURES].fillna(0)

    # Ensemble prediction across all LOO models
    all_preds = []
    for oof_season, model in models.items():
        dtest = xgb.DMatrix(X[FEATURES].values)
        margin_preds = model.predict(dtest)
        probs = np.clip(spline_model(np.clip(margin_preds, -SPLINE_CLIP, SPLINE_CLIP)), 0.01, 0.99)
        all_preds.append(probs)
    X["P_A_beats_B"] = np.array(all_preds).mean(axis=0)

    matchups = X[["T1_TeamID", "T2_TeamID", "P_A_beats_B"]].copy()
    matchups.columns = ["TeamID_A", "TeamID_B", "P_A_beats_B"]

    print(f"  [xgboost_model] {len(matchups):,} matchup probabilities generated")
    return matchups
