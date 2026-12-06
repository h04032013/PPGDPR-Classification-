import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC, LinearSVC

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Other", "Collect Personal Information", "Data Retention Period", "Data Processing Purposes", "Contact Details",
         "Right to Access", "Right to Rectify or Erase", "Right to Restrict of Processing", "Right to Object to Processing",
         "Right to Data Portability", "Right to Lodge a Complaint"]

def label_name(label) -> str:
    return NAMES[int(label)] if 0 <= int(label) < len(NAMES) else f"Unknown ({label})"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SVM on PPGDPR sentence embeddings (5-fold CV, folds grouped by policy file)")
    parser.add_argument("--input_npz", type=Path, required=True, help="Embeddings .npz from core/embed.py")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "data" / "results", help="Metrics CSVs (default: data/results)")
    parser.add_argument("--figures_dir", type=Path, default=ROOT / "data" / "figures_plots", help="Confusion matrix PNG (default: data/figures_plots)")
    parser.add_argument("--no_balance", action="store_true", help="Train without class balancing (default is balanced)")
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="rbf", help="linear is much faster on 18k+ sentences")
    parser.add_argument("--C", type=float, default=1.0)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    d = np.load(args.input_npz)
    X, y, groups = d["embeddings"], d["label"], d["filename"]
    classes = sorted(set(y), key=int)
    name = f"svm_{args.kernel}"
    weight = None if args.no_balance else "balanced"

    # Every sentence is predicted exactly once, by a model that never saw its policy file
    pred = np.empty_like(y)
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups):
        model = (SVC(kernel="rbf", C=args.C, class_weight=weight, cache_size=1000) if args.kernel == "rbf"
                 else LinearSVC(C=args.C, class_weight=weight, dual=False, max_iter=5000))
        pred[test] = model.fit(X[train], y[train]).predict(X[test])

    cm = confusion_matrix(y, pred, labels=classes)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    precision, recall, _, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    table = pd.DataFrame({"class": [label_name(c) for c in classes], "support": support, "accuracy": (cm.sum() - fp - fn) / cm.sum(),
                          "precision": precision, "recall": recall}, index=classes)
    macro = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    print(table.round(3).to_string())
    print(f"\nOverall accuracy {np.mean(y == pred):.3f} | macro precision {macro[0]:.3f}, recall {macro[1]:.3f}, F1 {macro[2]:.3f}")

    tag = f"{args.input_npz.stem}_{name}" + ("_unbalanced" if args.no_balance else "")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / f"{tag}_per_class_metrics.csv")
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(args.output_dir / f"{tag}_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=classes, display_labels=[f"{c}: {label_name(c)}" for c in classes],
                                            normalize="true", values_format=".2f", xticks_rotation=45, cmap="Blues", ax=ax)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_title(f"{tag} (held-out predictions; each row sums to 1)")
    fig.tight_layout()
    fig.savefig(args.figures_dir / f"{tag}_confusion_matrix.png", dpi=150)

if __name__ == "__main__":
    main()