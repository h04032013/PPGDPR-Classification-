import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED_COLUMNS = {"label", "sentence", "filename"}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a stratified subset of the PPGDPR JSON")
    parser.add_argument("--input_json", type=Path, required=True, help="Full-dataset JSON produced by the preprocessing script")
    parser.add_argument("--output_json", type=Path, required=True, help="Where to write the subset JSON")
    parser.add_argument("--target_size", type=int, default=7000, help="Approximate number of samples in the subset (default: 7000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    return parser.parse_args()

def load_dataframe(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    df = pd.DataFrame(data["records"])
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input JSON is missing columns: {sorted(missing)}")
    df["label"] = df["label"].astype(str)
    return df

#========AI Assisted Code Begin: Claude Sonnet 5.5, "Given repo [repo link], give me a function to slice my data with a distribution of classes proportional to full dataset keeping xxx and xxx as command line arguments"
def allocate_per_class(counts: pd.Series, target_size: int) -> pd.Series:
    exact = counts / counts.sum() * target_size
    alloc = np.floor(exact).astype(int)
    leftover = target_size - int(alloc.sum())
    by_remainder = (exact - alloc).sort_values(ascending=False).index
    for label in by_remainder[:leftover]:
        alloc[label] += 1
    return alloc

def stratified_subset(df: pd.DataFrame, target_size: int, seed: int) -> pd.DataFrame:
    if target_size > len(df):
        raise ValueError(f"target_size ({target_size}) is larger than the dataset ({len(df)})")

    counts = df["label"].value_counts()
    alloc = allocate_per_class(counts, target_size)

    parts = []
    for label, n in alloc.items():
        if n == 0:
            print(f"Warning: class {label} received 0 samples (too rare for this target size)")
            continue
        parts.append(df[df["label"] == label].sample(n=n, random_state=seed))

    subset = pd.concat(parts)
    # Keep original order so record_index still points back to the full dataset
    return subset.sort_values("record_index").reset_index(drop=True) if "record_index" in subset else subset.sort_index()
#========AI Assisted Code End

def print_comparison(full: pd.DataFrame, subset: pd.DataFrame) -> None:
    table = pd.DataFrame({
        "full_n": full["label"].value_counts(),
        "subset_n": subset["label"].value_counts(),
    }).fillna(0).astype(int)
    table["full_%"] = (table["full_n"] / table["full_n"].sum() * 100).round(2)
    table["subset_%"] = (table["subset_n"] / table["subset_n"].sum() * 100).round(2)
    print(table.sort_index(key=lambda s: s.astype(int)).to_string())
    print(f"\nFull: {len(full)} records -> Subset: {len(subset)} records")

def save_json(subset: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = subset.drop(columns=["sentence_length_words"], errors="ignore").to_dict(orient="records")
    output = {"dataset": "PPGDPR", "num_records": len(records), "records": records}
    with path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

def main() -> None:
    args = parse_args()
    df = load_dataframe(args.input_json)
    subset = stratified_subset(df, args.target_size, args.seed)
    print_comparison(df, subset)
    save_json(subset, args.output_json)

if __name__ == "__main__":
    main()