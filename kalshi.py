"""
Kalshi prediction market data for March Madness 2026.

Fetches round-level advancement odds from Kalshi's public API and derives
head-to-head win probabilities for all possible tournament matchups.

Derivation:
    P(A advances past R) = P(A reaches R+1) / P(A reaches R)
    P(A beats B | both reach R) ≈ P(A past R) / [P(A past R) + P(B past R)]
"""

import numpy as np
import pandas as pd
import requests
import json
import os

DATA_DIR = "data"
CACHE_FILE = "data/kalshi_cache.json"
API_BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Kalshi event tickers for each round advancement
# These map to "Will [team] reach [round]?" markets
ROUND_EVENTS = {
    "R32":      "KXMARMADROUND-26RO32",   # Reach Round of 32
    "S16":      "KXMARMADROUND-26S16",     # Reach Sweet 16
    "E8":       "KXMARMADROUND-26E8",      # Reach Elite 8
    "F4":       "KXMARMADROUND-26F4",      # Reach Final Four
    "NCG":      "KXMARMADROUND-26T2",      # Reach Championship Game
    "Champion": "KXMARMAD-26",             # Win Championship
}

# Round progression for computing conditional advancement
# P(advance past R) = P(reach next_round) / P(reach R)
ROUND_ORDER = ["R64", "R32", "S16", "E8", "F4", "NCG", "Champion"]


def _fetch_markets(event_ticker):
    """Fetch all markets for a given event ticker from Kalshi API."""
    markets = []
    cursor = None
    while True:
        params = {"event_ticker": event_ticker, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        resp = requests.get(f"{API_BASE}/markets", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        markets.extend(data.get("markets", []))
        cursor = data.get("cursor", "")
        if not cursor:
            break
    return markets


def _parse_team_name(market):
    """Extract team name from a Kalshi market."""
    # yes_sub_title typically has the team name (e.g., "Duke")
    name = market.get("yes_sub_title", "")
    if not name:
        # Fallback: parse from title
        name = market.get("title", "")
    return name.strip()


def _get_midpoint_prob(market):
    """Get implied probability as midpoint of yes bid/ask, falling back to last price."""
    yes_bid = float(market.get("yes_bid_dollars", 0) or 0)
    yes_ask = float(market.get("yes_ask_dollars", 0) or 0)
    last_price = float(market.get("last_price_dollars", 0) or 0)

    if yes_bid > 0 and yes_ask > 0:
        return (yes_bid + yes_ask) / 2
    elif last_price > 0:
        return last_price
    return None


def _load_team_spelling_map():
    """
    Build a mapping from common team name variants to Kaggle TeamID.
    Uses MTeamSpellings.csv which has multiple spellings per team.
    """
    spellings = pd.read_csv(
        f"{DATA_DIR}/MTeamSpellings.csv", encoding="latin-1"
    )
    teams = pd.read_csv(f"{DATA_DIR}/MTeams.csv")

    # Build name -> TeamID from spellings
    name_to_id = {}
    for _, row in spellings.iterrows():
        name_to_id[row["TeamNameSpelling"].lower().strip()] = int(row["TeamID"])

    # Also add official team names
    for _, row in teams.iterrows():
        name_to_id[row["TeamName"].lower().strip()] = int(row["TeamID"])

    return name_to_id


def _match_team_name(kalshi_name, name_to_id):
    """Try to match a Kalshi team name to a Kaggle TeamID."""
    name = kalshi_name.lower().strip()

    # Direct match
    if name in name_to_id:
        return name_to_id[name]

    # Try without common suffixes/prefixes
    for variant in [name, name.replace(".", ""), name.replace("st ", "st. "),
                    name.replace("saint ", "st. "), name.replace("state", "st")]:
        if variant in name_to_id:
            return name_to_id[variant]

    # Substring match (last resort)
    for spelling, tid in name_to_id.items():
        if name in spelling or spelling in name:
            return tid

    return None


def fetch_kalshi_data():
    """
    Fetch Kalshi round-level advancement probabilities for all teams.

    Returns a dict: {round_name: {team_name: probability}}
    Also caches the raw data to avoid repeated API calls.
    """
    # Check cache first
    if os.path.exists(CACHE_FILE):
        print("  [kalshi] Loading from cache...")
        with open(CACHE_FILE, "r") as f:
            return json.load(f)

    print("  [kalshi] Fetching from Kalshi API...")
    round_probs = {}

    for round_name, event_ticker in ROUND_EVENTS.items():
        print(f"    Fetching {round_name} ({event_ticker})...")
        try:
            markets = _fetch_markets(event_ticker)
            probs = {}
            for m in markets:
                if m.get("status") not in ("active", "closed", "determined", "finalized"):
                    continue
                team = _parse_team_name(m)
                prob = _get_midpoint_prob(m)
                if team and prob is not None and prob > 0:
                    probs[team] = prob
            round_probs[round_name] = probs
            print(f"      Found {len(probs)} teams")
        except Exception as e:
            print(f"      Warning: Failed to fetch {round_name}: {e}")
            round_probs[round_name] = {}

    # Cache results
    with open(CACHE_FILE, "w") as f:
        json.dump(round_probs, f, indent=2)

    return round_probs


def build_kalshi_matrix(data):
    """
    Build a pairwise win probability matrix from Kalshi prediction market data.

    Uses round-level advancement odds to derive head-to-head conditionals:
        P(A beats B | both reach R) ≈ P(A past R) / [P(A past R) + P(B past R)]

    where P(A past R) = P(A reaches R+1) / P(A reaches R).

    We average across all rounds to get a single head-to-head probability.

    Parameters
    ----------
    data : dict
        The data dict from load_data() in main.py.

    Returns
    -------
    pd.DataFrame with columns: TeamID_A, TeamID_B, P_A_beats_B
    """
    print("\n[kalshi] Building Kalshi probability matrix...")

    round_probs = fetch_kalshi_data()

    if not any(round_probs.values()):
        print("  [kalshi] No data available. Returning empty matrix.")
        return pd.DataFrame(columns=["TeamID_A", "TeamID_B", "P_A_beats_B"])

    # Map Kalshi team names to Kaggle TeamIDs
    name_to_id = _load_team_spelling_map()
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026]
    tourney_team_ids = set(seeds_2026["TeamID"].unique())

    # Build: TeamID -> {round: P(reach round)}
    # R64 probability is 1.0 for all tourney teams (they're in the tournament)
    team_round_probs = {}

    # Collect all unique team names across rounds and map them
    all_kalshi_names = set()
    for probs in round_probs.values():
        all_kalshi_names.update(probs.keys())

    kalshi_to_kaggle = {}
    unmatched = []
    for name in all_kalshi_names:
        tid = _match_team_name(name, name_to_id)
        if tid and tid in tourney_team_ids:
            kalshi_to_kaggle[name] = tid
        else:
            unmatched.append(name)

    if unmatched:
        print(f"  [kalshi] Warning: {len(unmatched)} teams unmatched: {unmatched[:10]}")

    print(f"  [kalshi] Matched {len(kalshi_to_kaggle)} teams to Kaggle IDs")

    # Build team_round_probs: TeamID -> {round: probability}
    for round_name, probs in round_probs.items():
        for kalshi_name, prob in probs.items():
            tid = kalshi_to_kaggle.get(kalshi_name)
            if tid is None:
                continue
            if tid not in team_round_probs:
                team_round_probs[tid] = {"R64": 1.0}
            team_round_probs[tid][round_name] = prob

    # Derive head-to-head probabilities
    # For each pair of teams, compute P(A beats B) averaged across rounds
    tourney_teams = sorted(tourney_team_ids)
    matchups = []

    for i, t1 in enumerate(tourney_teams):
        for j, t2 in enumerate(tourney_teams):
            if t1 >= t2:
                continue

            probs_a = team_round_probs.get(t1, {})
            probs_b = team_round_probs.get(t2, {})

            # For each round where both teams have data, compute conditional
            h2h_probs = []
            for r_idx in range(len(ROUND_ORDER) - 1):
                r_curr = ROUND_ORDER[r_idx]
                r_next = ROUND_ORDER[r_idx + 1]

                p_a_curr = probs_a.get(r_curr)
                p_a_next = probs_a.get(r_next)
                p_b_curr = probs_b.get(r_curr)
                p_b_next = probs_b.get(r_next)

                if all(v is not None and v > 0.001 for v in [p_a_curr, p_a_next, p_b_curr, p_b_next]):
                    # P(advance past round) = P(reach next round) / P(reach this round)
                    p_a_advance = min(p_a_next / p_a_curr, 1.0)
                    p_b_advance = min(p_b_next / p_b_curr, 1.0)

                    denom = p_a_advance + p_b_advance
                    if denom > 0:
                        h2h_probs.append(p_a_advance / denom)

            if h2h_probs:
                p_a_wins = np.mean(h2h_probs)
            else:
                # Fallback: use championship probability ratio
                champ_a = probs_a.get("Champion", 0)
                champ_b = probs_b.get("Champion", 0)
                if champ_a + champ_b > 0:
                    p_a_wins = champ_a / (champ_a + champ_b)
                else:
                    p_a_wins = 0.5  # no data

            matchups.append({
                "TeamID_A": t1,
                "TeamID_B": t2,
                "P_A_beats_B": np.clip(p_a_wins, 0.01, 0.99),
            })

    result = pd.DataFrame(matchups)
    print(f"  [kalshi] {len(result):,} matchup probabilities derived")
    return result


# Maps Kalshi round names to our simulation result column names.
# Kalshi "R32" = "will team reach R32?" = probability of winning their R64 game.
_KALSHI_TO_SIM_COL = {
    "R32":      "P_R64",
    "S16":      "P_R32",
    "E8":       "P_S16",
    "F4":       "P_E8",
    "NCG":      "P_F4",
    "Champion": "P_Champion",
}


def build_kalshi_sim_results(data):
    """
    Build a simulation-results DataFrame directly from Kalshi's round-level
    market odds, bypassing pairwise probability conversion entirely.

    Kalshi quotes P(team reaches each round) directly from prediction markets.
    This is the same quantity that run_monte_carlo() estimates via simulation,
    so Kalshi's values can be plugged in at that level without any lossy
    intermediate conversion to pairwise probabilities.

    Returns a DataFrame with the same schema as run_monte_carlo():
        TeamID, TeamName, P_R64, P_R32, P_S16, P_E8, P_F4, P_Champion
    Teams with no Kalshi data have NaN for all P_ columns.
    """
    print("\n[kalshi] Building Kalshi sim results from direct market odds...")

    round_probs = fetch_kalshi_data()

    name_to_id = _load_team_spelling_map()
    seeds_2026 = data["seeds"][data["seeds"]["Season"] == 2026]
    tourney_team_ids = set(seeds_2026["TeamID"].unique())
    team_name_map = dict(zip(data["teams"]["TeamID"], data["teams"]["TeamName"]))

    # Map all Kalshi team names to Kaggle TeamIDs
    all_kalshi_names = set(n for probs in round_probs.values() for n in probs)
    kalshi_to_kaggle = {}
    for name in all_kalshi_names:
        tid = _match_team_name(name, name_to_id)
        if tid and tid in tourney_team_ids:
            kalshi_to_kaggle[name] = tid

    # Build TeamID -> {sim_col: probability}
    team_data = {}
    for kalshi_round, sim_col in _KALSHI_TO_SIM_COL.items():
        for kalshi_name, prob in round_probs.get(kalshi_round, {}).items():
            tid = kalshi_to_kaggle.get(kalshi_name)
            if tid is None:
                continue
            team_data.setdefault(tid, {})[sim_col] = float(prob)

    sim_cols = ["P_R64", "P_R32", "P_S16", "P_E8", "P_F4", "P_Champion"]
    rows = []
    for tid in sorted(tourney_team_ids):
        row = {"TeamID": tid, "TeamName": team_name_map.get(tid, tid)}
        t_data = team_data.get(tid, {})
        for col in sim_cols:
            row[col] = t_data.get(col, float("nan"))
        rows.append(row)

    result = pd.DataFrame(rows)
    covered = result["P_Champion"].notna().sum()
    print(f"  [kalshi] Direct sim results built: {covered}/{len(result)} teams with championship data")
    return result
