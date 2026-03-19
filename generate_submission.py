"""
Generate a Kaggle submission CSV from the ensemble_matrix.csv.

Reads SampleSubmissionStage2.csv as the template (all required matchup IDs),
fills in predictions from ensemble_matrix.csv, and defaults to 0.5 for any
matchup not covered by the ensemble (non-tournament team pairs).

Output: outputs/submission.csv
"""

import pandas as pd

SAMPLE_PATH = "data/SampleSubmissionStage2.csv"
ENSEMBLE_PATH = "outputs/ensemble_matrix.csv"
OUTPUT_PATH = "outputs/submission.csv"


def main():
    sample = pd.read_csv(SAMPLE_PATH)
    ensemble = pd.read_csv(ENSEMBLE_PATH)

    # Build lookup: (TeamID_A, TeamID_B) -> prob, where A < B
    lookup = {
        (int(row.TeamID_A), int(row.TeamID_B)): row.P_A_beats_B
        for row in ensemble.itertuples(index=False)
    }

    # Parse team IDs from sample ID column: "2026_1101_1102" -> (1101, 1102)
    split = sample["ID"].str.split("_", expand=True)
    sample["TeamID_A"] = split[1].astype(int)
    sample["TeamID_B"] = split[2].astype(int)

    # Map predictions; default to 0.5 for matchups not in ensemble
    sample["Pred"] = sample.apply(
        lambda r: lookup.get((r.TeamID_A, r.TeamID_B), 0.5), axis=1
    )

    result = sample[["ID", "Pred"]]
    result.to_csv(OUTPUT_PATH, index=False)

    filled = (sample["Pred"] != 0.5).sum()
    print(f"Submission written to {OUTPUT_PATH}")
    print(f"  Total rows: {len(result):,}")
    print(f"  Filled from ensemble: {filled:,}")
    print(f"  Defaulted to 0.5: {len(result) - filled:,}")


if __name__ == "__main__":
    main()
