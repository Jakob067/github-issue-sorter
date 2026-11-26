import json

import pytest

from sorter import dataset
from sorter.dataset import category_for, month_windows, normalize, search_query


def item(number, labels=("bug",), title="Editor crashes on save", body="It crashes.", **extra):
    return {"id": 1000 + number, "number": number, "html_url": f"https://github.com/microsoft/vscode/issues/{number}",
            "title": title, "body": body, "created_at": f"2023-01-{number % 28 + 1:02d}T10:00:00Z",
            "labels": list(labels), "state": "closed", **extra}


@pytest.mark.parametrize("labels, expected", [
    (["bug"], "Bug"),
    (["feature-request", "good first issue"], "Feature Request"),
    (["*question", "terminal"], "Question"),
    (["question"], None),           # not the label VS Code uses
    (["Bug"], None),                # labels are matched exactly
    (["bug", "feature-request"], None),
    ([], None),
])
def test_label_mapping_uses_exact_repository_labels(labels, expected):
    assert category_for(labels) == expected


def test_normalize_drops_pull_requests_conflicts_and_copies():
    rows, dropped = normalize([
        item(1),
        item(1),                                                   # same id again
        item(2, pull_request=True),
        item(3, labels=("bug", "*question")),
        item(4, labels=("upstream",)),
        item(5, title="[Bug] Editor crashes on save"),             # same text once prefix is removed
        item(6, html_url="https://example.com/microsoft/vscode/issues/6"),
        item(7, title="Add a minimap toggle", labels=("feature-request", "good first issue")),
    ])
    assert [r["meta"]["number"] for r in rows] == [1, 7]
    assert dropped == {"duplicate id": 1, "pull request or foreign URL": 2,
                       "no or conflicting target label": 2, "identical text": 1}


def test_missing_description_is_allowed_and_empty_title_is_dropped():
    rows, dropped = normalize([item(1, body=None), item(2, title="[Bug]", body="text")])
    assert len(rows) == 1 and rows[0]["text"]["body"] == ""
    assert dropped == {"empty title": 1}


def test_text_and_metadata_are_kept_apart():
    row = normalize([item(1)])[0][0]
    assert set(row["text"]) == {"title", "body"}
    assert "user" not in json.dumps(row)


def test_month_windows_are_disjoint_and_cover_month_ends():
    assert list(month_windows("2024-01", "2024-03")) == [
        ("2024-01-01", "2024-01-31"), ("2024-02-01", "2024-02-29"), ("2024-03-01", "2024-03-31")]
    assert list(month_windows("2024-12", "2025-01"))[1] == ("2025-01-01", "2025-01-31")


def test_search_query_excludes_other_target_labels():
    query = search_query("bug", "2024-01-01", "2024-01-31")
    assert 'label:"bug"' in query and '-label:"feature-request"' in query and '-label:"*question"' in query
    assert "is:issue" in query


def test_failed_import_keeps_existing_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "data" / "issues.jsonl"
    existing.parent.mkdir()
    existing.write_text("previous dataset\n")

    def offline(*_args, **_kwargs):
        raise RuntimeError("Network error: offline")

    monkeypatch.setattr(dataset, "github_search", offline)
    with pytest.raises(SystemExit):
        dataset.main(["--start", "2024-01", "--end", "2024-01"])
    assert existing.read_text() == "previous dataset\n"
