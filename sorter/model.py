"""Train on earlier months, select C on validation, evaluate on later months."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from sorter.data import DATA, LABELS, features

MODEL = Path("artifacts/model.joblib")
CLASSES = list(LABELS.values())


def split(rows):
    groups = [[], [], []]
    for row in rows:
        month = row["meta"]["month"]
        index = 0 if month < "2023-07" else 1 if month < "2024-01" else 2
        groups[index].append(row)
    for group in groups:
        counts = Counter(labels(group))
        if any(counts[c] < 5 for c in CLASSES):
            raise ValueError(f"Too few examples per class in a split: {counts}")
    return groups


def texts(rows):
    return [features(r["title"], r["body"]) for r in rows]


def labels(rows):
    return [r["meta"]["category"] for r in rows]


def train(rows):
    train_rows, valid, _ = split(rows)
    x, y = texts(train_rows), labels(train_rows)
    scores, best, best_score = {}, None, -1
    for c in (0.5, 2.0):
        model = Pipeline([("vectors", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
                          ("classifier", LogisticRegression(C=c, max_iter=500, random_state=42))])
        model.fit(x, y)
        score = f1_score(labels(valid), model.predict(texts(valid)), average="macro")
        scores[c] = score
        if score > best_score:
            best, best_score = model, score
    return {"model": best, "validation": scores,
            "history": [dict(title=r["title"], **r["meta"]) for r in train_rows],
            "matrix": best.named_steps["vectors"].transform(x)}


def evaluate(bundle, rows):
    train_rows, valid, test = split(rows)
    y, x = labels(test), texts(test)
    baseline = DummyClassifier(strategy="most_frequent").fit(texts(train_rows), labels(train_rows))
    report = {"splits": [dict(Counter(labels(g))) for g in (train_rows, valid, test)],
              "validation_macro_f1": bundle["validation"], "matrix_order": CLASSES}
    for name, predictor in (("baseline", baseline), ("model", bundle["model"])):
        pred = predictor.predict(x)
        report[name] = classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0)
        report[name + "_matrix"] = confusion_matrix(y, pred, labels=CLASSES).tolist()
    report["errors"] = [dict(title=r["title"], **r["meta"], predicted=str(p))
                        for r, p in zip(test, pred) if r["meta"]["category"] != p]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    args = parser.parse_args()
    try:
        raw = DATA.read_bytes()
        rows = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if args.command == "train":
            bundle = train(rows)
            bundle["digest"] = digest
            MODEL.parent.mkdir(exist_ok=True)
            tmp = MODEL.with_suffix(".tmp")
            joblib.dump(bundle, tmp, compress=3)
            tmp.replace(MODEL)
            print("Validation macro-F1:", bundle["validation"])
        else:
            bundle = joblib.load(MODEL)
            if bundle["digest"] != digest:
                raise ValueError("Dataset changed. Retrain before evaluating.")
            report = evaluate(bundle, rows)
            MODEL.with_name("evaluation.json").write_text(json.dumps(report, indent=2))
            print("Test macro-F1:", {k: report[k]["macro avg"]["f1-score"] for k in ("baseline","model")})
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{args.command} failed: {exc}\n")


if __name__ == "__main__":
    main()
