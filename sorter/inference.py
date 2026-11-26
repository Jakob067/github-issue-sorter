"""Load the trained model and analyze one issue. Used by the web app and tests."""
from pathlib import Path

import joblib

from sorter.preprocessing import MAX_BODY_CHARS, clean_issue_text

MODEL_PATH = Path("artifacts/model.joblib")
TRAIN_COMMAND = "python -m sorter.training train"
MAX_TITLE_CHARS = 256  # GitHub's own limit for issue titles
MAX_RESULTS = 3

# Minimum cosine similarity for a historical issue to be shown. This is a
# heuristic chosen by reading validation queries (`python -m sorter.training
# retrieval-check`), not a value tuned on human relevance judgments.
SIMILARITY_THRESHOLD = 0.2


class InputError(ValueError):
    """The user's input cannot be analyzed; the message is shown in the UI."""


class ModelUnavailable(RuntimeError):
    """No trained model could be loaded."""


def load_model(path=MODEL_PATH):
    # joblib uses pickle, which can run code while loading. Only load files
    # this project created locally with the training command.
    path = Path(path)
    if not path.exists():
        raise ModelUnavailable(f"No trained model found at {path}. Run `{TRAIN_COMMAND}` first.")
    try:
        bundle = joblib.load(path)
        bundle["pipeline"].named_steps["tfidf"]
    except Exception as error:  # a corrupt or incompatible file can raise almost anything
        raise ModelUnavailable(f"The model at {path} could not be loaded ({type(error).__name__}). "
                               f"Run `{TRAIN_COMMAND}` again.") from error
    return bundle


def issue_url(number):
    # Links are rebuilt from the stored issue number instead of trusting a URL string.
    return f"https://github.com/microsoft/vscode/issues/{int(number)}"


def find_similar(bundle, vector, threshold=SIMILARITY_THRESHOLD, limit=MAX_RESULTS):
    """Return up to `limit` training issues ranked by cosine similarity.

    TF-IDF rows are L2-normalized, so a dot product equals cosine similarity.
    """
    if vector.nnz == 0:
        return []
    scores = (bundle["index_matrix"] @ vector.T).toarray().ravel()
    hits, seen_ids, seen_titles = [], set(), set()
    for index in scores.argsort()[::-1]:
        if scores[index] < threshold or len(hits) == limit:
            break
        issue = bundle["index_meta"][index]
        title_key = " ".join(issue["title"].casefold().split())
        # Skip repeated reports that share a title; they would add no new information.
        if issue["id"] in seen_ids or title_key in seen_titles:
            continue
        seen_ids.add(issue["id"])
        seen_titles.add(title_key)
        hits.append({"title": issue["title"], "category": issue["category"], "url": issue_url(issue["number"]),
                     "score": round(float(scores[index]), 3)})
    return hits


def analyze(bundle, title, body=""):
    """Classify one issue and look for similar historical issues.

    Returns a dict with `category` (None if the text has no known words),
    `estimates` (model probabilities, not calibrated), `similar` and `notes`.
    """
    title = (title or "").strip()
    body = body or ""
    if not title:
        raise InputError("Please enter an issue title.")
    if len(title) > MAX_TITLE_CHARS:
        raise InputError(f"The title is longer than {MAX_TITLE_CHARS} characters, GitHub's limit for issue titles.")
    notes = []
    if len(body) > MAX_BODY_CHARS:
        notes.append(f"Only the first {MAX_BODY_CHARS:,} characters of the description were analyzed.")
    text = clean_issue_text(title, body)
    if not text:
        raise InputError("Nothing is left to analyze after removing template text. Please describe the issue in words.")
    pipeline = bundle["pipeline"]
    vector = pipeline.named_steps["tfidf"].transform([text])
    if vector.nnz == 0:
        # Without a single known word the classifier would just return its
        # bias; that is not a prediction worth showing.
        return {"category": None, "estimates": [], "similar": [], "notes": notes}
    probabilities = pipeline.named_steps["classifier"].predict_proba(vector)[0]
    classes = list(pipeline.named_steps["classifier"].classes_)
    estimates = sorted(zip(classes, probabilities), key=lambda pair: -pair[1])
    return {
        "category": estimates[0][0],
        "estimates": [{"category": c, "value": round(float(p), 3)} for c, p in estimates],
        "similar": find_similar(bundle, vector),
        "notes": notes,
    }
