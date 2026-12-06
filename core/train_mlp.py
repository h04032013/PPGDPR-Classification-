import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["Other", "Collect Personal Information", "Data Retention Period", "Data Processing Purposes", "Contact Details",
         "Right to Access", "Right to Rectify or Erase", "Right to Restrict of Processing", "Right to Object to Processing",
         "Right to Data Portability", "Right to Lodge a Complaint"]

def label_name(label) -> str:
    return NAMES[int(label)] if 0 <= int(label) < len(NAMES) else f"Unknown ({label})"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLP on PPGDPR sentence embeddings (5-fold CV, folds grouped by policy file)")
    parser.add_argument("--input_npz", type=Path, required=True, help="Embeddings .npz from core/embed.py")
    parser.add_argument("--output_dir", type=Path, required=True, help="Metrics CSVs (default: data/results)")
    parser.add_argument("--figures_dir", type=Path, required=True, help="Confusion matrix PNG (default: data/figures_plots), add training params used")
    parser.add_argument("--no_balance", action="store_true", help="Train without class balancing (default is balanced)")
    parser.add_argument("--hidden", type=str, default="256", help="Hidden layer sizes, comma separated, e.g. 256 or 256,128")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    d = np.load(args.input_npz)
    X, y, groups = d["embeddings"], d["label"], d["filename"]
    classes = sorted(set(y), key=int)
    name = "mlp"
    hidden = tuple(int(h) for h in args.hidden.split(","))

    pred = np.empty_like(y)
    curves = []
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups):
        weights = None if args.no_balance else compute_sample_weight("balanced", y[train])
        model = MLPClassifier(hidden, batch_size=128, early_stopping=True, n_iter_no_change=10, max_iter=200, random_state=42)
        pred[test] = model.fit(X[train], y[train], sample_weight=weights).predict(X[test])
        curves.append((model.loss_curve_, model.validation_scores_))

    cm = confusion_matrix(y, pred, labels=classes)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp

#Begin - AI Assisted Code Claude sonnet 5.5 :Given this MLP training script [inserrt my script as an attachment] for PPGDPR classification using text emneddings, how would I calculate precision and recall then save it to my data directory"
    precision, recall, _, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    table = pd.DataFrame({"class": [label_name(c) for c in classes], "support": support, "accuracy": (cm.sum() - fp - fn) / cm.sum(),
                          "precision": precision, "recall": recall}, index=classes)
    macro = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    print(table.round(3).to_string())
    print(f"\nOverall accuracy {np.mean(y == pred):.3f} | macro precision {macro[0]:.3f}, recall {macro[1]:.3f}, F1 {macro[2]:.3f}")
#End - AI Assisted code

    figure_dir_prefix = f"{args.input_npz.stem}_{name}" + ("_unbalanced" if args.no_balance else "_balanced")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / f"{figure_dir_prefix}_per_class_metrics.csv")
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(args.output_dir / f"{figure_dir_prefix}_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=classes, display_labels=[f"{c}: {label_name(c)}" for c in classes],
                                            normalize="true", values_format=".2f", xticks_rotation=45, cmap="Blues", ax=ax)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.set_title(f"{figure_dir_prefix} (held-out predictions; each row sums to 1)")
    fig.tight_layout()
    fig.savefig(args.figures_dir / f"{figure_dir_prefix}_confusion_matrix.png", dpi=150)

    fig, (ax_loss, ax_val) = plt.subplots(1, 2, figsize=(11, 4))
    for fold, (loss, val) in enumerate(curves, start=1):
        ax_loss.plot(range(1, len(loss) + 1), loss, label=f"fold {fold}")
        ax_val.plot(range(1, len(val) + 1), val, label=f"fold {fold}")
    ax_loss.set(xlabel="Epoch", ylabel="Training loss", title="MLP training loss")
    ax_val.set(xlabel="Epoch", ylabel="Validation accuracy", title="Validation (10% of each training fold)")
    ax_loss.legend()
    fig.suptitle(figure_dir_prefix)
    fig.tight_layout()
    fig.savefig(args.figures_dir / f"{figure_dir_prefix}_loss_curve.png", dpi=150)

if __name__ == "__main__":
    main()