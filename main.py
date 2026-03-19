"""
March Madness 2026 Bracket Prediction Pipeline
"""

import pandas as pd
import numpy as np
from visualize import visualize_bracket
from xgboost_model import build_xgboost_matrix
from kalshi import build_kalshi_matrix, build_kalshi_sim_results

DATA_DIR = "data"
OUTPUT_DIR = "outputs"

MIN_SEASONS_BRIER = 10  # minimum tourney seasons to compute a reliable Brier score
MIN_SEASONS_ENSEMBLE = 1  # minimum seasons to be included in 2026 ensemble (just needs 2026 data)
PRE_TOURNEY_START = 118
PRE_TOURNEY_END = 133
MONTE_CARLO_SIMS = 10_000
ESPN_POINTS = {1: 10, 2: 20, 3: 40, 4: 80, 5: 160, 6: 320}  # round -> points


# =============================================================================
# Step 1: Load raw data
# =============================================================================

def load_data():
    """Load all relevant CSVs from the data directory."""
    data = {
        "massey":  pd.read_csv(f"{DATA_DIR}/MMasseyOrdinals.csv"),
        "seeds":   pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv"),
        "teams":   pd.read_csv(f"{DATA_DIR}/MTeams.csv"),
        "results": pd.read_csv(f"{DATA_DIR}/MNCAATourneyCompactResults.csv"),
        "slots":   pd.read_csv(f"{DATA_DIR}/MNCAATourneySlots.csv"),
    }
    print(f"[load_data] Loaded {len(data)} datasets.")
    for name, df in data.items():
        print(f"  {name}: {len(df):,} rows")
    return data


# =============================================================================
# Step 2: Filter eligible ranking systems
# =============================================================================

def get_eligible_systems(data):
    """
    Returns two lists:
      - brier_systems: systems with >= MIN_SEASONS_BRIER of historical coverage
        (enough data to compute a reliable Brier score)
      - ensemble_systems: systems with any 2026 pre-tourney rankings
        (included in the ensemble even if Brier history is thin)

    Systems in ensemble_systems but not brier_systems get the median
    calibrated weight in build_ensemble_matrix.
    """
    massey = data["massey"]
    tourney_seasons = set(data["seeds"]["Season"].unique())

    pre_tourney = massey[
        (massey["RankingDayNum"] >= PRE_TOURNEY_START) &
        (massey["RankingDayNum"] <= PRE_TOURNEY_END) &
        (massey["Season"].isin(tourney_seasons))
    ]

    coverage = (
        pre_tourney.groupby("SystemName")["Season"]
        .nunique()
        .reset_index()
        .rename(columns={"Season": "SeasonsCovered"})
    )

    brier_systems = coverage[
        coverage["SeasonsCovered"] >= MIN_SEASONS_BRIER
    ]["SystemName"].tolist()

    # Ensemble: any system that has 2026 pre-tourney data
    has_2026 = massey[
        (massey["Season"] == 2026) &
        (massey["RankingDayNum"] >= PRE_TOURNEY_START) &
        (massey["RankingDayNum"] <= PRE_TOURNEY_END)
    ]["SystemName"].unique().tolist()

    ensemble_systems = list(set(brier_systems) | set(has_2026))

    print(f"[get_ensemble_systems] {len(brier_systems)} systems for Brier calibration (>= {MIN_SEASONS_BRIER} seasons)")
    print(f"[get_ensemble_systems] {len(ensemble_systems)} systems for 2026 ensemble (incl. {len(has_2026)} with 2026 data)")
    return brier_systems, ensemble_systems


# =============================================================================
# Step 3: Convert ordinal ranks to win probabilities (log5)
# =============================================================================

def ranks_to_win_probs(data, brier_systems):
    """
    For each eligible system and each historical tournament game, derive a
    win probability using a log5 formula applied to ordinal ranks.

    Rank -> strength score: s = 1 / rank
    Log5: P(A beats B) = s_A / (s_A + s_B)

    Returns a DataFrame with columns:
        Season, SystemName, TeamID, Rank, Strength
    and a separate matchup DataFrame with P(WTeam beats LTeam).
    """
    massey = data["massey"]
    results = data["results"]

    # Filter massey to pre-tourney window and eligible systems
    pre_tourney = massey[
        (massey["RankingDayNum"] >= PRE_TOURNEY_START) &
        (massey["RankingDayNum"] <= PRE_TOURNEY_END) &
        (massey["SystemName"].isin(brier_systems))
    ].copy()

    # Use the most recent ranking within the window for each team/season/system
    pre_tourney = (
        pre_tourney.sort_values("RankingDayNum", ascending=False)
        .groupby(["Season", "SystemName", "TeamID"], as_index=False)
        .first()
    )

    # Strength score
    pre_tourney["Strength"] = 1.0 / pre_tourney["OrdinalRank"]

    # Join to historical tourney results (winner and loser)
    games = results[["Season", "WTeamID", "LTeamID"]].copy()

    # Merge winner strength
    games = games.merge(
        pre_tourney[["Season", "SystemName", "TeamID", "Strength"]].rename(
            columns={"TeamID": "WTeamID", "Strength": "WStrength"}
        ),
        on=["Season", "WTeamID"], how="inner"
    )
    # Merge loser strength
    games = games.merge(
        pre_tourney[["Season", "SystemName", "TeamID", "Strength"]].rename(
            columns={"TeamID": "LTeamID", "Strength": "LStrength"}
        ),
        on=["Season", "SystemName", "LTeamID"], how="inner"
    )

    # Log5 win probability for the actual winner
    games["PredictedWinnerProb"] = games["WStrength"] / (games["WStrength"] + games["LStrength"])

    print(f"[ranks_to_win_probs] {len(games):,} game-system predictions generated")
    return pre_tourney, games


# =============================================================================
# Step 4: Compute Brier scores and derive weights
# =============================================================================

def compute_brier_weights(games):
    """
    For each eligible system, compute mean Brier score across all historical
    tournament games where that system had rankings for both teams.

    Brier score: BS = mean((p - o)^2), where o=1 (predicted winner won).
    Lower is better -> weight = 1 / mean_BS, then normalize.

    Returns a Series: SystemName -> normalized weight.
    """
    # outcome is always 1 (WTeam won by construction)
    games = games.copy()
    games["BrierTerm"] = (games["PredictedWinnerProb"] - 1.0) ** 2

    brier = (
        games.groupby("SystemName")["BrierTerm"]
        .mean()
        .rename("MeanBrierScore")
        .reset_index()
        .sort_values("MeanBrierScore")
    )

    brier["Weight"] = 1.0 / brier["MeanBrierScore"]
    brier["Weight"] /= brier["Weight"].sum()

    print(f"[compute_brier_weights] Brier scores computed for {len(brier)} systems")
    print(brier.head(10).to_string(index=False))

    brier.to_csv(f"{OUTPUT_DIR}/brier_scores.csv", index=False)
    return brier.set_index("SystemName")["Weight"]


# =============================================================================
# Step 5: Build ensemble win probability matrix for 2026
# =============================================================================

def build_massey_matrix(data, ensemble_systems, weights):
    """
    For every possible matchup between 2026 tournament teams, compute a
    weighted win probability using Massey ordinal rankings and log5.

    Vectorized: builds a (systems x teams) strength matrix, then computes
    all pairwise log5 probabilities in one broadcast operation.

    Returns a DataFrame: TeamID_A, TeamID_B, P_A_beats_B.
    """
    massey = data["massey"]
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026]
    tourney_teams = sorted(seeds_2026["TeamID"].unique())

    # Get most recent pre-tourney rankings for 2026
    pre_2026 = massey[
        (massey["Season"] == 2026) &
        (massey["RankingDayNum"] >= PRE_TOURNEY_START) &
        (massey["RankingDayNum"] <= PRE_TOURNEY_END) &
        (massey["SystemName"].isin(ensemble_systems))
    ].copy()

    pre_2026 = (
        pre_2026.sort_values("RankingDayNum", ascending=False)
        .groupby(["SystemName", "TeamID"], as_index=False)
        .first()
    )
    pre_2026["Strength"] = 1.0 / pre_2026["OrdinalRank"]
    pre_2026 = pre_2026[pre_2026["TeamID"].isin(tourney_teams)]

    # Pivot to (SystemName x TeamID) strength matrix; missing = NaN
    strength_pivot = pre_2026.pivot(index="SystemName", columns="TeamID", values="Strength")
    strength_pivot = strength_pivot.reindex(index=ensemble_systems, columns=tourney_teams)

    # Weight vector: calibrated systems use Brier weight; uncalibrated get median weight
    median_weight = float(weights.median())
    w = np.array([weights.get(s, median_weight) for s in ensemble_systems])
    w = w / w.sum()  # renormalize after filling medians

    # For each system, compute pairwise log5: P(i beats j) = s_i / (s_i + s_j)
    S = strength_pivot.values  # shape (num_systems, num_teams)

    S_col = S[:, :, np.newaxis]   # (num_sys, num_teams, 1)
    S_row = S[:, np.newaxis, :]   # (num_sys, 1, num_teams)

    with np.errstate(invalid="ignore", divide="ignore"):
        P = S_col / (S_col + S_row)  # (num_sys, num_teams, num_teams)

    has_both = (~np.isnan(S_col)) & (~np.isnan(S_row))

    eff_w = np.where(has_both, w[:, np.newaxis, np.newaxis], 0.0)
    eff_w_sum = eff_w.sum(axis=0)

    P_filled = np.where(has_both, P, 0.0)
    ensemble = np.sum(eff_w * P_filled, axis=0) / np.where(eff_w_sum > 0, eff_w_sum, 1.0)

    n = len(tourney_teams)
    idx_a, idx_b = np.triu_indices(n, k=1)
    matchups = pd.DataFrame({
        "TeamID_A": [tourney_teams[i] for i in idx_a],
        "TeamID_B": [tourney_teams[j] for j in idx_b],
        "P_A_beats_B": ensemble[idx_a, idx_b],
    })

    print(f"[build_massey_matrix] {len(matchups):,} matchup probabilities computed for {n} teams")
    return matchups


# =============================================================================
# Step 5b: Combine all probability sources into final ensemble
# =============================================================================

# Source weights for the final ensemble.
# Markets are well-calibrated so get a high weight; XGBoost is a strong ML
# model; Massey ordinals are the broadest but least sophisticated.
SOURCE_WEIGHTS = {
    "massey":  0.05,
    "xgboost": 0.25,
    "kalshi":  0.7,
}


def build_ensemble_matrix(source_matrices):
    """
    Combine multiple probability source matrices into a single ensemble.

    Each source provides a DataFrame with (TeamID_A, TeamID_B, P_A_beats_B).
    Sources are combined using SOURCE_WEIGHTS. If a source is missing a matchup,
    the remaining sources are renormalized to fill the gap.

    Parameters
    ----------
    source_matrices : dict
        {source_name: DataFrame} where each DataFrame has columns
        TeamID_A, TeamID_B, P_A_beats_B.

    Returns
    -------
    pd.DataFrame with columns: TeamID_A, TeamID_B, P_A_beats_B
    """
    print("\n[build_ensemble_matrix] Combining sources...")

    # Collect all unique matchups across sources
    all_matchups = set()
    for name, df in source_matrices.items():
        if df is not None and len(df) > 0:
            for _, row in df.iterrows():
                a, b = int(row["TeamID_A"]), int(row["TeamID_B"])
                all_matchups.add((min(a, b), max(a, b)))

    # Build ensemble
    rows = []
    for a, b in sorted(all_matchups):
        weighted_sum = 0.0
        weight_sum = 0.0

        for name, df in source_matrices.items():
            if df is None or len(df) == 0:
                continue
            w = SOURCE_WEIGHTS.get(name, 0)
            if w == 0:
                continue

            # Look up this matchup in the source
            match = df[
                ((df["TeamID_A"] == a) & (df["TeamID_B"] == b)) |
                ((df["TeamID_A"] == b) & (df["TeamID_B"] == a))
            ]
            if len(match) > 0:
                row = match.iloc[0]
                if int(row["TeamID_A"]) == a:
                    p = row["P_A_beats_B"]
                else:
                    p = 1.0 - row["P_A_beats_B"]
                weighted_sum += w * p
                weight_sum += w

        if weight_sum > 0:
            p_ensemble = weighted_sum / weight_sum
        else:
            p_ensemble = 0.5

        rows.append({"TeamID_A": a, "TeamID_B": b, "P_A_beats_B": p_ensemble})

    matchups = pd.DataFrame(rows)
    matchups.to_csv(f"{OUTPUT_DIR}/ensemble_matrix.csv", index=False)

    active_sources = [n for n, df in source_matrices.items() if df is not None and len(df) > 0]
    print(f"[build_ensemble_matrix] {len(matchups):,} matchups from {len(active_sources)} sources: {active_sources}")
    for name in active_sources:
        print(f"  {name}: weight={SOURCE_WEIGHTS.get(name, 0):.0%}, {len(source_matrices[name]):,} matchups")
    return matchups


# =============================================================================
# Step 6: Monte Carlo bracket simulation
# =============================================================================

def run_monte_carlo(data, matrix):
    """
    Simulate the 2026 tournament MONTE_CARLO_SIMS times.
    At each game, draw the winner probabilistically from the ensemble matrix.

    Returns a DataFrame: TeamID -> P(reaches each round).
    """
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026].copy()
    slots = data["slots"][data["slots"]["Season"] == 2026].copy()

    # Build probability lookup dict for fast access: (team_a, team_b) -> P(a wins)
    prob_lookup = {}
    for _, row in matrix.iterrows():
        a, b, p = int(row["TeamID_A"]), int(row["TeamID_B"]), row["P_A_beats_B"]
        prob_lookup[(a, b)] = p
        prob_lookup[(b, a)] = 1.0 - p

    def get_prob(a, b):
        return prob_lookup.get((a, b), 0.5)

    # Build initial seed -> team mapping from slots
    # Seeds are formatted like 'W01', 'X02', etc.
    seed_to_team = dict(zip(seeds_2026["Seed"], seeds_2026["TeamID"]))

    # Count how many times each team wins each round
    # "R64" = won first-round game, "Champion" = won championship
    rounds = ["R64", "R32", "S16", "E8", "F4", "Champion"]
    reach_counts = {int(team): {r: 0 for r in rounds} for team in seeds_2026["TeamID"]}

    sorted_slots = _sort_slots(slots)

    for _ in range(MONTE_CARLO_SIMS):
        # slot -> current occupant (team ID)
        slot_occupant = {k: int(v) for k, v in seed_to_team.items()}

        for _, game in sorted_slots.iterrows():
            strong_seed = game["StrongSeed"]
            weak_seed = game["WeakSeed"]
            winner_slot = game["Slot"]

            team_a = slot_occupant.get(strong_seed)
            team_b = slot_occupant.get(weak_seed)

            if team_a is None or team_b is None:
                continue

            p = get_prob(team_a, team_b)
            winner = team_a if np.random.random() < p else team_b
            slot_occupant[winner_slot] = winner

            # Record the winner as having won this round
            round_name = _slot_to_round(winner_slot)
            if round_name and winner in reach_counts:
                reach_counts[winner][round_name] += 1

    # Convert to probabilities
    rows = []
    for team, counts in reach_counts.items():
        row = {"TeamID": team}
        for r in rounds:
            row[f"P_{r}"] = counts[r] / MONTE_CARLO_SIMS
        rows.append(row)

    sim_results = pd.DataFrame(rows)

    # Merge team names
    teams = data["teams"]
    sim_results = sim_results.merge(teams[["TeamID", "TeamName"]], on="TeamID", how="left")
    sim_results = sim_results.sort_values("P_Champion", ascending=False)

    sim_results.to_csv(f"{OUTPUT_DIR}/simulation_results.csv", index=False)
    print(f"[run_monte_carlo] {MONTE_CARLO_SIMS:,} simulations complete")
    print(sim_results[["TeamName", "P_R64", "P_S16", "P_E8", "P_F4", "P_Champion"]].head(16).to_string(index=False))
    return sim_results


def _slot_to_round(slot):
    """
    Map a winner slot name to the round label that winner just won.
    R6CH winner = Champion; R5 winner = advanced to NCG (F4 win); etc.
    """
    mapping = {
        "R1": "R64", "R2": "R32", "R3": "S16",
        "R4": "E8",  "R5": "F4",  "R6": "Champion"
    }
    for prefix, name in mapping.items():
        if slot.startswith(prefix):
            return name
    return None


def _sort_slots(slots_df):
    """
    Return slots sorted so play-in games (non-R prefix) come first,
    followed by R1 → R6 in order. This ensures each round's inputs
    are resolved before the round is played.
    """
    def key(slot):
        return (1, slot) if slot.startswith("R") else (0, slot)
    return slots_df.iloc[slots_df["Slot"].map(key).argsort()]


# =============================================================================
# Step 6b: Blend model sim results with Kalshi direct round odds
# =============================================================================

def blend_sim_results(model_sim, kalshi_sim):
    """
    Blend Monte Carlo simulation results with Kalshi's direct round-level odds.

    model_sim comes from run_monte_carlo() (Massey + XGBoost pairwise probs).
    kalshi_sim comes from build_kalshi_sim_results() (raw market probabilities).

    The blend weight for each source is taken from SOURCE_WEIGHTS:
        model_weight  = massey + xgboost weights
        kalshi_weight = kalshi weight

    For teams missing from Kalshi, model probabilities are used as-is.
    If one source is None, the other is returned unchanged.
    """
    model_weight = SOURCE_WEIGHTS.get("massey", 0) + SOURCE_WEIGHTS.get("xgboost", 0)
    kalshi_weight = SOURCE_WEIGHTS.get("kalshi", 0)
    total = model_weight + kalshi_weight

    if model_sim is None:
        return kalshi_sim
    if kalshi_sim is None or kalshi_weight == 0:
        return model_sim

    w_model = model_weight / total
    w_kalshi = kalshi_weight / total

    sim_cols = ["P_R64", "P_R32", "P_S16", "P_E8", "P_F4", "P_Champion"]

    blended = model_sim.set_index("TeamID").copy()
    kalshi_idx = kalshi_sim.set_index("TeamID")

    for col in sim_cols:
        for tid in blended.index:
            k_val = kalshi_idx.loc[tid, col] if tid in kalshi_idx.index else float("nan")
            if not pd.isna(k_val):
                blended.loc[tid, col] = w_model * blended.loc[tid, col] + w_kalshi * k_val

    result = blended.reset_index()
    print(f"\n[blend_sim_results] Blended model ({w_model:.0%}) + Kalshi ({w_kalshi:.0%})")
    return result


# =============================================================================
# Step 7: Optimize picks for expected ESPN points
# =============================================================================

def picks_filename():
    """Generate a bracket picks filename reflecting the active SOURCE_WEIGHTS."""
    parts = [f"{w}{name}" for name, w in SOURCE_WEIGHTS.items() if w > 0]
    return f"bracket_picks_{'_'.join(parts)}.csv"


def _print_and_save_picks(picks, team_name, total_ev):
    print(f"\n[dynamic_optimize] Total expected ESPN points: {total_ev:.1f}")
    print(f"[dynamic_optimize] Recommended bracket picks:")
    for slot, team in sorted(picks.items()):
        print(f"  {slot}: {team_name.get(team, team)}")
    picks_df = pd.DataFrame([
        {"Slot": slot, "TeamID": team, "TeamName": team_name.get(team, team)}
        for slot, team in picks.items()
    ])
    out_path = f"{OUTPUT_DIR}/{picks_filename()}"
    picks_df.to_csv(out_path, index=False)
    print(f"[dynamic_optimize] Saved to {out_path}")
    return picks


def greedy_optimize(data, matrix, sim_results):
    """
    Greedy round-by-round pick optimization.
    For each game slot, pick the team that maximizes expected points
    given the ESPN scoring system and simulated advancement probabilities.

    Returns a dict: slot -> picked TeamID.
    """
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026].copy()
    slots = data["slots"][data["slots"]["Season"] == 2026].copy()
    teams = data["teams"]

    seed_to_team = dict(zip(seeds_2026["Seed"], seeds_2026["TeamID"]))

    p_reach = sim_results.set_index("TeamID")
    round_points = {"R64": 10, "R32": 20, "S16": 40, "E8": 80, "F4": 160, "Champion": 320}

    picks = {}
    slot_occupant = {k: int(v) for k, v in seed_to_team.items()}

    for _, game in _sort_slots(slots).iterrows():
        strong_seed = game["StrongSeed"]
        weak_seed = game["WeakSeed"]
        winner_slot = game["Slot"]

        team_a = slot_occupant.get(strong_seed)
        team_b = slot_occupant.get(weak_seed)

        if team_a is None or team_b is None:
            continue

        round_name = _slot_to_round(winner_slot)
        points = round_points.get(round_name, 0)

        def get_p(team, rnd):
            if team not in p_reach.index or not rnd:
                return 0.0
            v = p_reach.loc[team, f"P_{rnd}"]
            return float(v) if pd.notna(v) else 0.0

        winner = team_a if get_p(team_a, round_name) >= get_p(team_b, round_name) else team_b
        picks[winner_slot] = winner
        slot_occupant[winner_slot] = winner

    total_ev = sum(
        round_points.get(_slot_to_round(slot), 0) * get_p(team, _slot_to_round(slot))
        for slot, team in picks.items()
    )

    team_name = teams.set_index("TeamID")["TeamName"]
    return _print_and_save_picks(picks, team_name, total_ev)


def dynamic_optimize(data, matrix, sim_results):
    """
    Dynamic programming bracket optimization.

    Exploits the bracket's binary tree structure to find globally optimal picks,
    maximizing total expected ESPN points across all slots simultaneously.

    For each sub-bracket, compute for every team T that could emerge as winner:
        f(sub_bracket, T) = max expected points from all picks within the
                            sub_bracket, given we pick T to win it.

    Recurrence (T from left half L, right half R, game round r):
        f(S, T) = f(L, T)                        # optimal picks within L, T winning
                + P_r(T) * points(r)              # this game's expected points
                + max_{O in R} f(R, O)            # R optimized independently

    The right half's best pick is independent of which team wins the left half,
    so it only needs to be computed once per node. This is what greedy misses.

    Returns a dict: slot -> picked TeamID.
    """
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026].copy()
    slots_df = data["slots"][data["slots"]["Season"] == 2026].copy()
    teams = data["teams"]

    seed_to_team = {str(row.Seed): int(row.TeamID) for _, row in seeds_2026.iterrows()}
    p_reach = sim_results.set_index("TeamID")
    round_points = {"R64": 10, "R32": 20, "S16": 40, "E8": 80, "F4": 160, "Champion": 320}

    # game_inputs[slot] = (strong_input_slot, weak_input_slot)
    game_inputs = {row.Slot: (row.StrongSeed, row.WeakSeed) for _, row in slots_df.iterrows()}
    game_slots = set(game_inputs.keys())

    # dp[slot] = {team: max_ev_within_sub_bracket_given_team_wins_slot}
    dp = {}
    # other_pick[(slot, winner)] = best team to pick for the other input slot
    other_pick = {}

    def p_win(team, round_name):
        if team not in p_reach.index or not round_name:
            return 0.0
        v = p_reach.loc[team, f"P_{round_name}"]
        return float(v) if pd.notna(v) else 0.0

    def compute(slot):
        if slot in dp:
            return dp[slot]

        # Leaf: a seed position occupied by exactly one team
        if slot not in game_slots:
            team = seed_to_team.get(slot)
            dp[slot] = {team: 0.0} if team is not None else {}
            return dp[slot]

        strong_slot, weak_slot = game_inputs[slot]
        left_map = compute(strong_slot)
        right_map = compute(weak_slot)

        round_name = _slot_to_round(slot)
        pts = round_points.get(round_name, 0)

        best_right = max(right_map, key=right_map.get) if right_map else None
        best_right_ev = right_map[best_right] if best_right else 0.0
        best_left = max(left_map, key=left_map.get) if left_map else None
        best_left_ev = left_map[best_left] if best_left else 0.0

        result = {}
        for T, within_ev in left_map.items():
            result[T] = within_ev + p_win(T, round_name) * pts + best_right_ev
            other_pick[(slot, T)] = best_right
        for T, within_ev in right_map.items():
            result[T] = within_ev + p_win(T, round_name) * pts + best_left_ev
            other_pick[(slot, T)] = best_left

        dp[slot] = result
        return result

    compute("R6CH")

    best_champ = max(dp["R6CH"], key=dp["R6CH"].get)
    total_ev = dp["R6CH"][best_champ]

    # Backtrack to recover the full set of picks
    picks = {}

    def backtrack(slot, winner):
        if slot not in game_slots:
            return
        picks[slot] = winner
        strong_slot, weak_slot = game_inputs[slot]
        left_teams = set(dp.get(strong_slot, {}).keys())
        other = other_pick.get((slot, winner))
        if winner in left_teams:
            backtrack(strong_slot, winner)
            if other is not None:
                backtrack(weak_slot, other)
        else:
            backtrack(weak_slot, winner)
            if other is not None:
                backtrack(strong_slot, other)

    backtrack("R6CH", best_champ)

    team_name = teams.set_index("TeamID")["TeamName"]
    return _print_and_save_picks(picks, team_name, total_ev)


# =============================================================================
# Main
# =============================================================================

def main():
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data = load_data()

    # Source 1: Massey ordinals (Brier-calibrated)
    brier_systems, ensemble_systems = get_eligible_systems(data)
    rankings, games = ranks_to_win_probs(data, brier_systems)
    weights = compute_brier_weights(games)
    massey_matrix = build_massey_matrix(data, ensemble_systems, weights)

    # Source 2: XGBoost ML model
    xgb_matrix = build_xgboost_matrix(data)

    # Massey + XGBoost combine into a pairwise matrix → Monte Carlo simulation
    # Kalshi is excluded here; it contributes directly at the sim-results level below
    matrix = build_ensemble_matrix({
        "massey": massey_matrix,
        "xgboost": xgb_matrix,
    })

    model_weight = SOURCE_WEIGHTS.get("massey", 0) + SOURCE_WEIGHTS.get("xgboost", 0)
    model_sim = run_monte_carlo(data, matrix) if model_weight > 0 else None

    # Source 3: Kalshi — contributes direct round-level market odds, bypassing
    # pairwise conversion to avoid the lossy intermediate transformation
    kalshi_sim = None
    if SOURCE_WEIGHTS.get("kalshi", 0) > 0:
        try:
            kalshi_sim = build_kalshi_sim_results(data)
        except Exception as e:
            print(f"\n[kalshi] Failed to fetch data: {e}")
            print("[kalshi] Proceeding without Kalshi data.")

    sim_results = blend_sim_results(model_sim, kalshi_sim)
    dynamic_optimize(data, matrix, sim_results)


if __name__ == "__main__":
    main()
