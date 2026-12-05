"""Score an external classifier on the team's frozen test set."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"


def compare(predictions, model):
    manifest = pd.read_csv(ROOT / "shared" / "split_manifest_70_15_15.csv")
    truth = manifest.loc[manifest.split == "test"].set_index("image_id").class_id
    rows = pd.read_csv(predictions).set_index("image_id", verify_integrity=True)
    missing = truth.index.difference(rows.index)
    extra = rows.index.difference(truth.index)
    if len(missing) or len(extra):
        raise ValueError(f"Test image IDs differ: {len(missing)} missing, {len(extra)} unexpected.")
    rows = rows.loc[truth.index]
    if not rows.class_id.eq(truth).all():
        raise ValueError("Submitted ground truth differs from the shared manifest.")
    labels = sorted(manifest.class_id.unique())
    if not rows.predicted_id.isin(labels).all():
        raise ValueError(f"Predicted IDs must be drawn from {labels}.")
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, rows.predicted_id, labels=labels, average="macro", zero_division=0
    )
    result = dict(model=model, images=len(truth), correct=int(rows.predicted_id.eq(truth).sum()),
                  accuracy=accuracy_score(truth, rows.predicted_id), precision_macro=precision,
                  recall_macro=recall, f1_macro=f1)
    baseline = pd.read_csv(METRICS / "comparison.csv")[list(result)]
    if model in baseline.model.values:
        raise ValueError("Use a distinct name for the submitted model.")
    return pd.concat([baseline, pd.DataFrame([result])], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = compare(args.predictions, args.model)
    if args.output:
        table.to_csv(args.output, index=False, mode="x")
    print(table.to_string(index=False))
