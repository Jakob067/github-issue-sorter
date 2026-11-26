"""Train, select and evaluate the issue classifier on time-ordered splits.

Usage:
    python -m sorter.training train            # fit variants on train, pick best on validation, save model
    python -m sorter.training retrieval-check  # inspect similar-issue scores on validation queries
    python -m sorter.training evaluate         # one final run on the held-out test period
"""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from sorter.dataset import CATEGORIES, MANIFEST_PATH, REPO, dataset_fingerprint, load_dataset
from sorter.inference import MODEL_PATH, find_similar
from sorter.preprocessing import clean_issue_text

# The split is drawn by creation time, not at random: the model is used on
# *future* issues, so it must be judged on issues newer than everything it
# learned from. A random split would let it see later versions of the same
# topics (new features, releases) during training and look better than it is.
# Boundaries were fixed before the first test evaluation.
TRAIN_BEFORE = "2024-07-01"  # train:      created before July 2024
TEST_FROM = "2025-01-01"     # validation: July-December 2024; test: from January 2025
SEED = 42
EVALUATION_PATH = Path("reports/evaluation.json")

# Few, deliberately chosen variants. Ordered from simplest to most complex:
# on a tie in validation macro-F1 the earlier (simpler) one wins.
VARIANTS = [
    {"ngram_range": (1, 1), "C": 1.0},
    {"ngram_range": (1, 1), "C": 4.0},
    {"ngram_range": (1, 2), "C": 1.0},
    {"ngram_range": (1, 2), "C": 4.0},
]


def split_by_time(rows, min_per_class=20):
    """Return (train, validation, test) lists in time order, checking class coverage."""
    rows = sorted(rows, key=lambda r: (r["meta"]["created_at"], r["meta"]["id"]))
    train = [r for r in rows if r["meta"]["created_at"] < TRAIN_BEFORE]
    validation = [r for r in rows if TRAIN_BEFORE <= r["meta"]["created_at"] < TEST_FROM]
    test = [r for r in rows if r["meta"]["created_at"] >= TEST_FROM]
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        counts = Counter(labels(part))
        if any(counts[c] < min_per_class for c in CATEGORIES):
            raise ValueError(f"Split '{name}' has fewer than {min_per_class} issues for a class: {dict(counts)}")
    return train, validation, test


def texts(rows):
    # Only title and body are used. Metadata such as labels, URL, dates or
    # author never enters the feature text.
    return [clean_issue_text(r["text"]["title"], r["text"]["body"]) for r in rows]


def labels(rows):
    return [r["meta"]["category"] for r in rows]


def build_pipeline(ngram_range, C):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=ngram_range,
                                  min_df=2, max_df=0.9, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=C, max_iter=2000, random_state=SEED)),
    ])


def train(rows, min_per_class=20):
    """Fit every variant on the training period and keep the best on validation."""
    train_rows, validation_rows, _ = split_by_time(rows, min_per_class)
    x_train, y_train = texts(train_rows), labels(train_rows)
    x_valid, y_valid = texts(validation_rows), labels(validation_rows)
    results, best, best_score = [], None, -1.0
    for variant in VARIANTS:
        # The vectorizer is fitted inside the pipeline on training texts only,
        # so vocabulary and IDF weights never see validation or test issues.
        pipeline = build_pipeline(**variant).fit(x_train, y_train)
        score = f1_score(y_valid, pipeline.predict(x_valid), labels=CATEGORIES, average="macro")
        results.append({"ngram_range": list(variant["ngram_range"]), "C": variant["C"],
                        "validation_macro_f1": round(score, 4)})
        if score > best_score + 1e-9:
            best, best_score, best_variant = pipeline, score, variant
    return {
        "pipeline": best,
        "classes": CATEGORIES,
        "selected_variant": {"ngram_range": list(best_variant["ngram_range"]), "C": best_variant["C"]},
        "variant_results": results,
        # Search index: training issues only, so neither validation nor test
        # issues can show up as "similar" results during evaluation.
        "index_matrix": best.named_steps["tfidf"].transform(x_train),
        "index_meta": [{"id": r["meta"]["id"], "number": r["meta"]["number"], "title": r["text"]["title"],
                        "category": r["meta"]["category"]} for r in train_rows],
        "source": {"repository": REPO, "train_issues": len(train_rows),
                   "train_period": [train_rows[0]["meta"]["created_at"][:10], train_rows[-1]["meta"]["created_at"][:10]]},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }


def per_class_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    return {
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "accuracy": round(float(np.mean(np.array(y_true) == np.array(y_pred))), 4),
        "per_class": {c: {k: round(report[c][k], 4) if k != "support" else int(report[c][k])
                          for k in ("precision", "recall", "f1-score", "support")} for c in CATEGORIES},
        "confusion_matrix": {"rows": "true category", "columns": "predicted category", "order": CATEGORIES,
                             "values": confusion_matrix(y_true, y_pred, labels=CATEGORIES).tolist()},
    }


def near_duplicate_check(bundle, rows, threshold=0.9):
    """Count test issues whose text is almost identical to a training issue."""
    vectors = bundle["pipeline"].named_steps["tfidf"].transform(texts(rows))
    best = (vectors @ bundle["index_matrix"].T).max(axis=1).toarray().ravel()
    pairs = [{"test_url": r["meta"]["url"], "score": round(float(s), 3)} for r, s in zip(rows, best) if s >= threshold]
    return {"threshold": threshold, "test_issues_with_near_duplicate_in_train": len(pairs), "examples": pairs[:5]}


def natural_mix_estimate(confusion, natural_counts):
    """Re-weight test confusion rates to the repository's natural class mix.

    The sample is (almost) balanced, but in the real issue stream questions
    are rare. Per-class recall does not depend on the mix; precision does.
    This applies the measured per-class prediction rates to the natural
    class shares. It is a derived estimate, not a separate measurement.
    """
    matrix = np.array(confusion, dtype=float)
    rates = matrix / matrix.sum(axis=1, keepdims=True)
    shares = np.array([natural_counts[c] for c in CATEGORIES], dtype=float)
    shares /= shares.sum()
    weighted = rates * shares[:, None]
    precision = np.diag(weighted) / weighted.sum(axis=0)
    recall = np.diag(rates)
    f1 = 2 * precision * recall / (precision + recall)
    return {"natural_shares": {c: round(float(s), 3) for c, s in zip(CATEGORIES, shares)},
            "estimated_precision": {c: round(float(p), 3) for c, p in zip(CATEGORIES, precision)},
            "recall": {c: round(float(r), 3) for c, r in zip(CATEGORIES, recall)},
            "estimated_macro_f1": round(float(f1.mean()), 3)}


def natural_counts_for_test_period():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    totals = Counter()
    for month, counts in manifest["natural_counts_per_month"].items():
        if month >= TEST_FROM[:7]:
            totals.update(counts)
    return totals


def evaluate(bundle, rows, min_per_class=20):
    train_rows, validation_rows, test_rows = split_by_time(rows, min_per_class)
    x_test, y_test = texts(test_rows), labels(test_rows)
    baseline = DummyClassifier(strategy="most_frequent").fit(texts(train_rows), labels(train_rows))
    model_pred = bundle["pipeline"].predict(x_test)
    model_report = per_class_report(y_test, model_pred)
    probabilities = bundle["pipeline"].predict_proba(x_test)
    classes = list(bundle["pipeline"].classes_)
    errors = [{"url": r["meta"]["url"], "title": r["text"]["title"], "true": r["meta"]["category"], "predicted": p,
               "model_estimate": round(float(prob[classes.index(p)]), 3)}
              for r, p, prob in zip(test_rows, model_pred, probabilities) if p != r["meta"]["category"]]
    return {
        "dataset_sha256": dataset_fingerprint(),
        "split_rule": {"train": f"created_at < {TRAIN_BEFORE}",
                       "validation": f"{TRAIN_BEFORE} <= created_at < {TEST_FROM}",
                       "test": f"created_at >= {TEST_FROM}"},
        "split_counts": {name: {c: Counter(labels(part))[c] for c in CATEGORIES}
                         for name, part in (("train", train_rows), ("validation", validation_rows), ("test", test_rows))},
        "split_periods": {name: [part[0]["meta"]["created_at"][:10], part[-1]["meta"]["created_at"][:10]]
                          for name, part in (("train", train_rows), ("validation", validation_rows), ("test", test_rows))},
        "selected_variant": bundle["selected_variant"],
        "variant_results": bundle["variant_results"],
        "fixed_parameters": {"tfidf": {"lowercase": True, "strip_accents": "unicode", "min_df": 2, "max_df": 0.9,
                                       "sublinear_tf": True},
                             "logistic_regression": {"max_iter": 2000, "random_state": SEED, "solver": "lbfgs"}},
        "baseline": {"strategy": f"always predict '{baseline.classes_[np.argmax(baseline.class_prior_)]}', the most "
                                 "frequent class in train (on a tie scikit-learn takes the first in sorted order)",
                     **per_class_report(y_test, baseline.predict(x_test))},
        "model": model_report,
        "model_reweighted_to_natural_mix": natural_mix_estimate(model_report["confusion_matrix"]["values"],
                                                                natural_counts_for_test_period()),
        "near_duplicates": near_duplicate_check(bundle, test_rows),
        "misclassified_test_issues": errors,
    }


def retrieval_check(bundle, rows, min_per_class=20, examples=8):
    """Print top similarity scores for validation queries to choose a threshold."""
    _, validation_rows, _ = split_by_time(rows, min_per_class)
    vectorizer = bundle["pipeline"].named_steps["tfidf"]
    tops = []
    for row in validation_rows:
        vector = vectorizer.transform(texts([row]))
        hits = find_similar(bundle, vector, threshold=0.0)
        tops.append(hits[0]["score"] if hits else 0.0)
    tops = np.array(tops)
    print("Top-1 cosine similarity over validation queries:")
    print("  percentiles 10/25/50/75/90:", np.round(np.percentile(tops, [10, 25, 50, 75, 90]), 3).tolist())
    for threshold in (0.1, 0.15, 0.2, 0.25, 0.3):
        print(f"  share of queries with at least one hit >= {threshold}: {np.mean(tops >= threshold):.2f}")
    rng = np.random.default_rng(SEED)
    for index in rng.choice(len(validation_rows), size=min(examples, len(validation_rows)), replace=False):
        row = validation_rows[index]
        vector = vectorizer.transform(texts([row]))
        print(f"\nQUERY  {row['meta']['url']}  {row['text']['title']}")
        for hit in find_similar(bundle, vector, threshold=0.0):
            print(f"  {hit['score']:.3f}  {hit['url']}  {hit['title']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "retrieval-check", "evaluate"])
    args = parser.parse_args(argv)
    try:
        rows = load_dataset()
        if args.command == "train":
            bundle = train(rows)
            bundle["dataset_sha256"] = dataset_fingerprint()
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            temporary = MODEL_PATH.with_suffix(".tmp")
            joblib.dump(bundle, temporary, compress=3)
            temporary.replace(MODEL_PATH)
            for result in bundle["variant_results"]:
                print(f"  ngram_range={tuple(result['ngram_range'])} C={result['C']}: "
                      f"validation macro-F1 {result['validation_macro_f1']:.3f}")
            print(f"Selected {bundle['selected_variant']}; saved to {MODEL_PATH}")
            return
        bundle = joblib.load(MODEL_PATH)
        if bundle.get("dataset_sha256") != dataset_fingerprint():
            raise ValueError("The dataset changed since training. Run `python -m sorter.training train` first.")
        if args.command == "retrieval-check":
            retrieval_check(bundle, rows)
            return
        report = evaluate(bundle, rows)
        EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVALUATION_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Test macro-F1: model {report['model']['macro_f1']:.3f}, baseline {report['baseline']['macro_f1']:.3f}")
        print(f"Saved {EVALUATION_PATH}")
    except FileNotFoundError as error:
        parser.exit(1, f"{args.command} failed: missing file {error.filename}. "
                       "Run `python -m sorter.dataset` (and `python -m sorter.training train`) first.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")


if __name__ == "__main__":
    main()
