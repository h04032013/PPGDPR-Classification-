import argparse
import json
import urllib.request
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support

NAMES = ["Other", "Collect Personal Information", "Data Retention Period", "Data Processing Purposes", "Contact Details",
         "Right to Access", "Right to Rectify or Erase", "Right to Restrict of Processing", "Right to Object to Processing",
         "Right to Data Portability", "Right to Lodge a Complaint"]

PROMPT = ("Classify this sentence from a website privacy policy into exactly one GDPR category. "
          + "\n".join(f"{i}: {n}" for i, n in enumerate(NAMES)) + '\nAnswer with JSON only, e.g. {"label": 3}.\n\nSentence: ')

SCHEMA = {"type": "object", "properties": {"label": {"type": "integer", "enum": list(range(len(NAMES)))}}, "required": ["label"]}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-shot classification of PPGDPR sentences with an Ollama chat model")
    parser.add_argument("--input_json", type=Path, required=True, help="JSON from the preprocessing/slicing scripts")
    parser.add_argument("--output_dir", type=Path, required=True, help="Metrics CSVs")
    parser.add_argument("--figures_dir", type=Path, required=True, help="Confusion matrix PNG")
    parser.add_argument("--model", type=str, default="gemma3:4b", help="Ollama chat model (default: gemma3:4b)")
    parser.add_argument("--host", type=str, default="http://localhost:11434", help="Ollama server URL")
    parser.add_argument("--limit", type=int, default=None, help="Only classify the first N records (quick test)")
    return parser.parse_args()

def classify(host: str, model: str, sentence: str) -> str:
    payload = json.dumps({"model": model, "prompt": PROMPT + sentence.strip(), "format": SCHEMA, "stream": False,
                          "options": {"temperature": 0}}).encode("utf-8")
    request = urllib.request.Request(f"{host.rstrip('/')}/api/generate", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        try:
            return str(json.loads(json.load(response)["response"])["label"])
        except (ValueError, KeyError):
            return "0"  # unreadable reply -> Other

def main() -> None:
    args = parse_args()
    with args.input_json.open(encoding="utf-8") as f:
        records = json.load(f)["records"][:args.limit]

    y = np.array([str(r["label"]) for r in records])
    pred = []
    for i, r in enumerate(records, 1):
        pred.append(classify(args.host, args.model, r["sentence"] or ""))
        print(f"\rClassified {i}/{len(records)}", end="", flush=True)
    print()
    pred = np.array(pred)

    classes = sorted(set(y), key=int)
    cm = confusion_matrix(y, pred, labels=classes)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    precision, recall, _, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    table = pd.DataFrame({"class": [NAMES[int(c)] for c in classes], "support": support, "accuracy": (cm.sum() - fp - fn) / cm.sum(),
                          "precision": precision, "recall": recall}, index=classes)
    macro = precision_recall_fscore_support(y, pred, labels=classes, average="macro", zero_division=0)
    print(table.round(3).to_string())
    print(f"\nOverall accuracy {np.mean(y == pred):.3f} | macro precision {macro[0]:.3f}, recall {macro[1]:.3f}, F1 {macro[2]:.3f}")

    tag = f"{args.input_json.stem}_llm_{args.model.replace(':', '-')}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / f"{tag}_per_class_metrics.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=classes, display_labels=[f"{c}: {NAMES[int(c)]}" for c in classes],
                                            normalize="true", values_format=".2f", xticks_rotation=45, cmap="Blues", ax=ax)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_title(f"{tag} (each row sums to 1)")
    fig.tight_layout()
    fig.savefig(args.figures_dir / f"{tag}_confusion_matrix.png", dpi=150)

if __name__ == "__main__":
    main()