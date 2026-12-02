import argparse
import json
from pathlib import Path
import csv
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_COLUMNS = {"label", "sentence", "filename"}

LABEL_NAMES = {
    "0": "Other",
    "1": "Collect Personal Information",
    "2": "Data Retention Period",
    "3": "Data Processing Purposes",
    "4": "Contact Details",
    "5": "Right to Access",
    "6": "Right to Rectify or Erase",
    "7": "Right to Restrict of Processing",
    "8": "Right to Object to Processing",
    "9": "Right to Data Portability",
    "10": "Right to Lodge a Complaint",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser( description="Write one PPGDPR TSV record to a JSON file and create preprocessing plots")
    parser.add_argument( "--dataset_path", type=Path, help=("Path to PPGDPR's data.tsv. If omitted, common side-by-side PPGDPR clone locations are checked."),)
    parser.add_argument("--input_json", type=Path, help="Input json path post slicing")
    parser.add_argument("--output_json", type=Path, help=f"JSON outputh path after conversion before slicing")
    parser.add_argument("--figures_dir", type=Path, required=True, help=f"Dir for plotting figs",)
    parser.add_argument("--plot_prefix", type=str, help="Prefix for figure filenames, e.g. 'subset' -> subset_class_distribution_pre.png")
    args = parser.parse_args()

    if args.dataset_path is not None and args.output_json is None:
        parser.error("--output_json is required when using --dataset_path")

    return args

class PPGDPRPipeline:

    def __init__(self, dataset_path: Path=None, output_json: Path=None, figures_dir: Path=None, input_json: Path=None, plot_prefix: str =""):
        self.dataset_path = dataset_path
        self.output_json = output_json
        self.input_json = input_json
        self.figures_dir = figures_dir
        self.plot_prefix = f"{plot_prefix}"

    def convert_tsv_to_dataframe(self) -> pd.DataFrame:
        records = []
    
        with self.dataset_path.open(encoding="utf-8-sig", newline="") as dataset_file:
            reader = csv.DictReader(dataset_file, delimiter="\t")
    
            for index, row in enumerate(reader):    
                records.append(
                    {
                        "record_index": index,
                        "sentence": row["sentence"] or "",
                        "label": row["label"] or "",
                        "label_name": LABEL_NAMES.get(row["label"], "Unknown"),
                        "filename": row["filename"] or "",
                    }
                )
        df = pd.DataFrame(records)
        df["sentence_length_words"] = (df["sentence"].fillna("").str.split().str.len())

        return df


    def load_json_to_dataframe(self) -> pd.DataFrame:
        with self.input_json.open(encoding="utf-8") as input_file:
            data = json.load(input_file)
 
        df = pd.DataFrame(data["records"])
 
        df["sentence"] = df["sentence"].fillna("")
        df["label"] = df["label"].astype(str)
        df["label_name"] = df["label"].map(LABEL_NAMES).fillna("Unknown")
        df["sentence_length_words"] = df["sentence"].str.split().str.len()
 
        return df

    def save_json(self, df: pd.DataFrame) -> None:
        self.output_json.parent.mkdir(parents=True, exist_ok=True)

#======Start: AI Assisted portion ChatGPT 5.6 Terra
        records = df.drop(columns=["sentence_length_words"]).to_dict(orient="records")

        output = {
            "dataset": "PPGDPR",
            "num_records": len(records),
            "records": records,
        }
#=======End: AI Assisted portion ChatGPT 5.6 Terra
        with self.output_json.open("w",encoding="utf-8",) as output_file:
            json.dump(output, output_file, indent=2)

    def plot_class_dist(self, df: pd.DataFrame) -> None:
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        df["label_name"].value_counts().plot(kind="bar", edgecolor="black")
        plt.xlabel("Class")
        plt.ylabel("Frequency")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout() 
        plt.savefig(self.figures_dir / f"{self.plot_prefix}_class_distribution_pre.png")
        plt.close()

    def plot_sentence_length(self, df: pd.DataFrame) -> None:
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        plt.figure(figsize=(15, 12))

        for index, (class_name, group) in enumerate(df.groupby("label_name"), start=1,):
            plt.subplot(4, 3, index)
            group["sentence_length_words"].plot(kind="hist",bins=20,alpha=0.5,label=class_name,)
            plt.title(f"Sentence Lengths: {class_name}")
            plt.xlabel("Sentence length (words)")
            plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(self.figures_dir/ f"{self.plot_prefix}_sentence_lengths_by_class.png")
        plt.close()

    def run(self) -> None:
        if self.input_json is not None:
            df = self.load_json_to_dataframe()
        else: 
            df = self.convert_tsv_to_dataframe()
            self.save_json(df)
        self.plot_class_dist(df)
        self.plot_sentence_length(df)

def main() -> None:
    args = parse_args()

    pipeline = PPGDPRPipeline(
        dataset_path=args.dataset_path,
        output_json=args.output_json,
        input_json=args.input_json,
        plot_prefix = args.plot_prefix,
        figures_dir=args.figures_dir,
    )
    pipeline.run()

if __name__ == "__main__":
    main()