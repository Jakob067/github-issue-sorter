"""A tiny, hand-written fixture dataset so tests run offline and fast."""
import pytest

from sorter.training import train

TOPICS = {
    "Bug": ["editor crashes when saving file", "terminal freezes after resize error",
            "debugger stops with exception on breakpoint", "extension host crash on startup"],
    "Feature Request": ["please add option to pin tabs", "support custom theme colors for minimap",
                        "allow configurable keyboard shortcut for zoom", "add setting to hide status bar"],
    "Question": ["how do i configure python interpreter path", "where can i find the settings json file",
                 "how to change default shell on windows", "what is the shortcut to open command palette"],
}
PERIODS = {"train": "2023-03-15", "validation": "2024-09-15", "test": "2025-02-15"}


def make_rows():
    rows, number = [], 1
    for period, day in PERIODS.items():
        for category, phrases in TOPICS.items():
            for repeat in range(3):
                for phrase in phrases:
                    rows.append({
                        "text": {"title": f"{phrase} {period} {repeat}", "body": "" if repeat else phrase},
                        "meta": {"id": number, "number": number, "url": f"https://github.com/microsoft/vscode/issues/{number}",
                                 "repo": "microsoft/vscode", "created_at": f"{day}T{repeat:02d}:00:00Z",
                                 "category": category, "labels": []},
                    })
                    number += 1
    return rows


@pytest.fixture(scope="session")
def rows():
    return make_rows()


@pytest.fixture(scope="session")
def bundle(rows):
    return train(rows, min_per_class=5)
