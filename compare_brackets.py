"""
Compare two bracket picks files from the outputs/ directory.

Run with no arguments for interactive selection:
    python compare_brackets.py

Or pass two filenames directly:
    python compare_brackets.py bracket_picks_100massey.csv bracket_picks_65massey_35xgboost.csv
"""

import glob
import os
import sys
import pandas as pd

DATA_DIR = "data"
OUTPUT_DIR = "outputs"

ROUND_ORDER = ["Play-In", "R1", "R2", "R3", "R4", "R5", "R6"]

ROUND_LABELS = {
    "Play-In": "Play-In",
    "R1": "Round of 64",
    "R2": "Round of 32",
    "R3": "Sweet 16",
    "R4": "Elite 8",
    "R5": "Final Four",
    "R6": "Championship",
}


def slot_round(slot):
    """Return the round key for a given slot string."""
    if slot.startswith("R6"):
        return "R6"
    if slot.startswith("R5"):
        return "R5"
    if slot.startswith("R4"):
        return "R4"
    if slot.startswith("R3"):
        return "R3"
    if slot.startswith("R2"):
        return "R2"
    if slot.startswith("R1"):
        return "R1"
    return "Play-In"


def load_seeds():
    """Return a dict TeamID -> seed number (int) for 2026 tournament teams."""
    seeds = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
    seeds_2026 = seeds[seeds["Season"] == 2026].copy()
    # Seed format: "W01", "X11a", etc. Extract the numeric part.
    seeds_2026["SeedNum"] = seeds_2026["Seed"].str.extract(r"(\d+)").astype(int)
    return dict(zip(seeds_2026["TeamID"], seeds_2026["SeedNum"]))


def chalk_pick(team_a, team_b, seed_map):
    """Return the TeamID that is the chalk (lower seed number = favored)."""
    seed_a = seed_map.get(team_a, 99)
    seed_b = seed_map.get(team_b, 99)
    if seed_a == seed_b:
        return None  # can't determine
    return team_a if seed_a < seed_b else team_b


def main(file1, file2):
    path1 = f"{OUTPUT_DIR}/{file1}"
    path2 = f"{OUTPUT_DIR}/{file2}"

    picks1 = pd.read_csv(path1).set_index("Slot")
    picks2 = pd.read_csv(path2).set_index("Slot")
    seed_map = load_seeds()

    all_slots = sorted(set(picks1.index) | set(picks2.index))

    # Group differences by round
    diffs_by_round = {r: [] for r in ROUND_ORDER}
    total = 0
    matching = 0

    for slot in all_slots:
        has1 = slot in picks1.index
        has2 = slot in picks2.index

        if has1 and has2:
            total += 1
            team1 = int(picks1.loc[slot, "TeamID"])
            team2 = int(picks2.loc[slot, "TeamID"])
            name1 = picks1.loc[slot, "TeamName"]
            name2 = picks2.loc[slot, "TeamName"]

            if team1 == team2:
                matching += 1
            else:
                chalk = chalk_pick(team1, team2, seed_map)
                s1_num = seed_map.get(team1, "?")
                s2_num = seed_map.get(team2, "?")
                rnd = slot_round(slot)
                diffs_by_round[rnd].append({
                    "slot": slot,
                    "pick1": f"({s1_num}) {name1}",
                    "pick2": f"({s2_num}) {name2}",
                    "chalk": chalk,
                    "chalk1": chalk == team1,
                    "chalk2": chalk == team2,
                })

    overlap_pct = 100.0 * matching / total if total > 0 else 0.0
    total_diffs = total - matching

    # Print header
    label1 = file1.replace(".csv", "")
    label2 = file2.replace(".csv", "")
    width = max(len(label1), len(label2), 30)

    print(f"\n{'='*70}")
    print(f"  Bracket Comparison")
    print(f"  A: {label1}")
    print(f"  B: {label2}")
    print(f"{'='*70}")
    print(f"  Overlap: {matching}/{total} slots agree ({overlap_pct:.1f}%)")
    print(f"  Differences: {total_diffs}")

    if total_diffs == 0:
        print("\n  Brackets are identical.")
        return

    # Chalk tally
    chalk_a = sum(1 for rnd in diffs_by_round.values() for d in rnd if d["chalk1"])
    chalk_b = sum(1 for rnd in diffs_by_round.values() for d in rnd if d["chalk2"])
    chalk_none = total_diffs - chalk_a - chalk_b

    print(f"\n  Chalk picks among differences:")
    print(f"    A goes chalk: {chalk_a}/{total_diffs}")
    print(f"    B goes chalk: {chalk_b}/{total_diffs}")
    if chalk_none:
        print(f"    Same seed / unknown: {chalk_none}")

    # Per-round breakdown
    for rnd in ROUND_ORDER:
        diffs = diffs_by_round[rnd]
        if not diffs:
            continue
        print(f"\n  {ROUND_LABELS[rnd]} - {len(diffs)} difference(s)")
        print(f"  {'Slot':<10}  {'A pick':<28}  {'B pick':<28}  Chalk")
        print(f"  {'-'*9}  {'-'*27}  {'-'*27}  {'-'*5}")
        for d in diffs:
            chalk_flag = "A" if d["chalk1"] else ("B" if d["chalk2"] else "-")
            print(f"  {d['slot']:<10}  {d['pick1']:<28}  {d['pick2']:<28}  {chalk_flag}")

    print()


def select_brackets():
    """List all bracket_picks_*.csv files and prompt the user to pick two."""
    pattern = os.path.join(OUTPUT_DIR, "bracket_picks_*.csv")
    files = sorted(glob.glob(pattern))
    if len(files) < 2:
        print("Need at least 2 bracket_picks_*.csv files in outputs/ to compare.")
        sys.exit(1)

    print("\nAvailable brackets:")
    for i, path in enumerate(files, 1):
        print(f"  {i}. {os.path.basename(path)}")

    while True:
        raw = input("\nEnter two numbers to compare (e.g. 1 2): ").strip()
        parts = raw.split()
        if len(parts) != 2:
            print("  Please enter exactly two numbers.")
            continue
        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            print("  Invalid input — enter integers only.")
            continue
        if not (1 <= a <= len(files) and 1 <= b <= len(files)):
            print(f"  Numbers must be between 1 and {len(files)}.")
            continue
        if a == b:
            print("  Choose two different brackets.")
            continue
        return os.path.basename(files[a - 1]), os.path.basename(files[b - 1])


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 1:
        file1, file2 = select_brackets()
        main(file1, file2)
    else:
        print("Usage: python compare_brackets.py [<file1> <file2>]")
        sys.exit(1)
