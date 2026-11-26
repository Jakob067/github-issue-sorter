"""Build a finite, repeatable sample of labeled VS Code issues."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO = "microsoft/vscode"
LABELS = {"bug": "Bug", "feature-request": "Feature Request", "*question": "Question"}
MONTHS = ["2022-01", "2022-04", "2022-07", "2022-10", "2023-01", "2023-04",
          "2023-07", "2023-10", "2024-01", "2024-04"]
DATA = Path("data/issues.json")
PREFIX = re.compile(r"^\s*(?:\[(?:bug(?: report)?|feature(?: request)?|question)\]|(?:bug(?: report)?|feature request|question)\s*:)\s*", re.I)
BOILER = re.compile(r"^\s*(?:issue type:.*|(?:\*\*)?type:\s*(?:bug|feature request|question)\b.*|#{1,6}\s.*|<!--.*?-->)\s*$", re.I)


def features(title, body):
    body = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    lines = [line for line in body.splitlines() if not BOILER.match(line)]
    text = PREFIX.sub("", title) + " " + " ".join(lines)
    return " ".join(re.sub(r"https?://\S+", " ", text).split())


def normalize(items):
    rows, seen = [], set()
    for item in sorted(items, key=lambda x: (x["created_at"], x["html_url"])):
        url = item["html_url"]
        if "pull_request" in item or not re.fullmatch(r"https://github\.com/microsoft/vscode/issues/\d+", url):
            continue
        targets = {LABELS[l["name"].lower()] for l in item["labels"] if l["name"].lower() in LABELS}
        title = item["title"].strip()
        body = (item.get("body") or "")[:20000]
        fingerprint = hashlib.sha256(features(title, body).casefold().encode()).hexdigest()
        if len(targets) != 1 or not title or url in seen or fingerprint in seen:
            continue
        seen.update((url, fingerprint))
        rows.append({"title": title, "body": body, "meta": {"url": url, "month": item["created_at"][:7],
                     "category": targets.pop()}})
    return rows


def fetch(params):
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "github-issue-sorter"}
    if token := os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    req = Request("https://api.github.com/search/issues?" + urlencode(params), headers=headers)
    for attempt in range(3):
        try:
            with urlopen(req, timeout=30) as response:
                payload = json.load(response)
            if payload.get("incomplete_results"):
                raise RuntimeError("GitHub returned incomplete search results. Retry the import.")
            return payload["items"]
        except HTTPError as exc:
            if exc.code not in (403, 429, 502, 503) or attempt == 2:
                raise RuntimeError(f"GitHub returned HTTP {exc.code}. Check access or retry later.") from exc
            reset = float(exc.headers.get("X-RateLimit-Reset", 0)) - time.time()
            delay = max(2, float(exc.headers.get("Retry-After", 0)), reset)
            if delay > 90:
                raise RuntimeError(f"Rate limited. Retry in {int(delay)+1}s.") from exc
            time.sleep(delay + 1)


def collect(limit):
    for month in MONTHS:
        for label in LABELS:
            exclude = " ".join(f'-label:"{other}"' for other in LABELS if other != label)
            q = f"repo:{REPO} is:issue created:{month}-01..{month}-28 label:\"{label}\" {exclude}"
            page, remaining = 1, limit
            while remaining:
                batch = fetch(dict(q=q, sort="created", order="asc", per_page=min(limit, 100), page=page))
                yield from batch[:remaining]
                remaining -= min(remaining, len(batch))
                if len(batch) < min(limit, 100):
                    break
                page += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Local JSON array of matching GitHub search items")
    parser.add_argument("--limit", type=int, default=25, choices=range(1, 1001), metavar="1..1000")
    args = parser.parse_args()
    try:
        items = json.loads(args.snapshot.read_text()) if args.snapshot else collect(args.limit)
        rows = normalize(items)
        if not rows:
            raise ValueError("No matching issues found")
        DATA.parent.mkdir(exist_ok=True)
        tmp = DATA.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False))
        tmp.replace(DATA)
        from collections import Counter
        print(len(rows), dict(Counter(r["meta"]["category"] for r in rows)))
    except (OSError, ValueError, RuntimeError, URLError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")


if __name__ == "__main__":
    main()
