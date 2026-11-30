import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create exploratory plots for the PPGDPR dataset." )
    parser.add_argument("--input-path", type=Path, required=True, help="Path to the JSON dataset.", )
    parser.add_argument( "--output-dir", type=Path, required=True, help="Folder where plots will be saved.",)
    return parser.parse_args()

def load_records(input_path: Path) -> pd.DataFrame:
    with input_path.open(encoding="utf-8") as file:
        payload = json.load(file)

    records = payload["records"]
    df = pd.DataFrame(records)
    df["sentence_length_words"] = df["sentence"].fillna("").str.split().str.len()

    return df

def plot_class_dist(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "class_distribution_pre.png"
    df["label_name"].value_counts().plot(kind="bar", edgecolor="black")
    plt.xlabel("Class")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout() 
    plt.savefig(output_path)
    plt.close()

def plot_sentence_length(df: pd.DataFrame, output_dir:Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(15, 12))

    for index, (class_name, group) in enumerate(df.groupby("label_name"), start=1,):
        plt.subplot(4, 3, index)
        group["sentence_length_words"].plot(kind="hist",bins=20,alpha=0.5,label=class_name,)
        plt.title(f"Sentence Lengths: {class_name}")
        plt.xlabel("Sentence length (words)")
        plt.ylabel("Frequency")
    plt.tight_layout()

    safe_name = class_name.lower().replace(" ", "_")
    output_path = output_dir / f"sentence_lengths_{safe_name}.png"
    plt.savefig(output_path)
    plt.close()

def main() -> None:
    args = parse_args()
    df = load_records(args.input_path)
    plot_class_dist(df, args.output_dir)
    plot_sentence_length(df, args.output_dir)

if __name__ == "__main__":
    main()