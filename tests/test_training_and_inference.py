import joblib
import pytest

from sorter.dataset import CATEGORIES
from sorter.inference import (InputError, ModelUnavailable, analyze, find_similar, load_model)
from sorter.training import split_by_time


def test_splits_are_ordered_in_time_and_share_no_ids(rows):
    train, validation, test = split_by_time(rows, min_per_class=5)
    assert max(r["meta"]["created_at"] for r in train) < min(r["meta"]["created_at"] for r in validation)
    assert max(r["meta"]["created_at"] for r in validation) < min(r["meta"]["created_at"] for r in test)
    ids = [{r["meta"]["id"] for r in part} for part in (train, validation, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_split_rejects_missing_class(rows):
    without_test_questions = [r for r in rows if not (r["meta"]["category"] == "Question"
                                                     and r["meta"]["created_at"] >= "2025")]
    with pytest.raises(ValueError, match="test"):
        split_by_time(without_test_questions, min_per_class=5)


def test_vectorizer_vocabulary_comes_from_training_texts_only(bundle):
    vocabulary = bundle["pipeline"].named_steps["tfidf"].vocabulary_
    assert "editor" in vocabulary
    # Every fixture title contains its period name; only training words may be known.
    assert "validation" not in vocabulary and "test" not in vocabulary


def test_prediction_on_fixture(bundle):
    result = analyze(bundle, "Editor crashes when saving", "")
    assert result["category"] == "Bug"
    assert {e["category"] for e in result["estimates"]} == set(CATEGORIES)
    assert analyze(bundle, "How do I configure the interpreter path?")["category"] == "Question"


def test_model_round_trip(bundle, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    loaded = load_model(path)
    assert analyze(loaded, "add option to pin tabs") == analyze(bundle, "add option to pin tabs")


def test_missing_or_broken_model_gives_training_command(tmp_path):
    with pytest.raises(ModelUnavailable, match="python -m sorter.training train"):
        load_model(tmp_path / "missing.joblib")
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"not a model")
    with pytest.raises(ModelUnavailable, match="could not be loaded"):
        load_model(broken)


def test_similar_issues_are_unique_at_most_three_and_from_training(bundle, rows):
    train_ids = {r["meta"]["id"] for r in split_by_time(rows, min_per_class=5)[0]}
    hits = analyze(bundle, "terminal freezes after resize")["similar"]
    assert 0 < len(hits) <= 3
    assert len({h["url"] for h in hits}) == len(hits)
    assert all(int(h["url"].rsplit("/", 1)[1]) in train_ids for h in hits)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert all(h["url"].startswith("https://github.com/microsoft/vscode/issues/") for h in hits)


def test_unknown_vocabulary_gives_no_category_and_no_hits(bundle):
    result = analyze(bundle, "zxqv blorptastic")
    assert result["category"] is None and result["similar"] == []
    vector = bundle["pipeline"].named_steps["tfidf"].transform(["zxqv"])
    assert find_similar(bundle, vector, threshold=0.0) == []


@pytest.mark.parametrize("title", ["", "   ", "x" * 300])
def test_invalid_titles_are_rejected(bundle, title):
    with pytest.raises(InputError):
        analyze(bundle, title)


def test_template_only_input_is_rejected(bundle):
    with pytest.raises(InputError, match="Nothing is left"):
        analyze(bundle, "[Bug]", "<!-- Describe the bug -->")


def test_long_description_is_truncated_with_note(bundle):
    result = analyze(bundle, "Editor crashes", "crash " * 5000)
    assert result["notes"] and "first 20,000 characters" in result["notes"][0]
