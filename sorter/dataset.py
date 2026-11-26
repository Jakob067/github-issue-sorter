"""Import labeled microsoft/vscode issues into a local, documented dataset.

Usage:
    python -m sorter.dataset                 # download via the GitHub Search API
    python -m sorter.dataset --from-raw      # rebuild from the cached raw download

An optional token is read from the GITHUB_TOKEN environment variable. It
raises the search rate limit from 10 to 30 requests per minute and is never
printed or written to disk.
"""
import argparse
import calendar
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sorter.preprocessing import clean_issue_text

REPO = "microsoft/vscode"
# Exact label names as used in the repository. "*question" is the label VS Code
# triagers put on issues that are usage questions rather than bugs or requests.
LABEL_TO_CATEGORY = {"bug": "Bug", "feature-request": "Feature Request", "*question": "Question"}
CATEGORIES = list(LABEL_TO_CATEGORY.values())

DATA_DIR = Path("data")
DATASET_PATH = DATA_DIR / "issues.jsonl"
RAW_PATH = DATA_DIR / "raw_search_items.jsonl"
MANIFEST_PATH = DATA_DIR / "manifest.json"
REPORT_MANIFEST_PATH = Path("reports/dataset_manifest.json")

DEFAULT_START, DEFAULT_END = "2023-01", "2025-06"
DEFAULT_LIMIT = 30
SEARCH_RESULT_CAP = 1000  # the Search API never returns more than 1000 results per query
ISSUE_URL = re.compile(r"https://github\.com/microsoft/vscode/issues/(\d+)")


def category_for(label_names):
    """Map the labels of one issue to a category, or None if absent or contradictory."""
    categories = {LABEL_TO_CATEGORY[name] for name in label_names if name in LABEL_TO_CATEGORY}
    return categories.pop() if len(categories) == 1 else None


def text_fingerprint(title, body):
    return hashlib.sha256(clean_issue_text(title, body).casefold().encode()).hexdigest()


def normalize(items):
    """Turn raw search items into dataset rows and count why items were dropped.

    Text (what the model may see) and metadata (what it must never see) are
    stored under separate keys so they cannot be mixed up by accident.
    """
    rows, seen_ids, seen_texts, dropped = [], set(), set(), Counter()
    for item in sorted(items, key=lambda x: (x["created_at"], x["number"])):
        url_match = ISSUE_URL.fullmatch(item.get("html_url", ""))
        if "pull_request" in item or not url_match:
            dropped["pull request or foreign URL"] += 1
            continue
        category = category_for(item["labels"])
        if category is None:
            dropped["no or conflicting target label"] += 1
            continue
        if item["id"] in seen_ids:
            dropped["duplicate id"] += 1
            continue
        seen_ids.add(item["id"])
        title = (item.get("title") or "").strip()
        body = item.get("body") or ""
        if not clean_issue_text(title, ""):
            # GitHub requires a title, so an empty one after cleaning means it
            # was only a prefix like "[Bug]". Such issues are too thin to keep.
            dropped["empty title"] += 1
            continue
        fingerprint = text_fingerprint(title, body)
        if fingerprint in seen_texts:
            dropped["identical text"] += 1
            continue
        seen_texts.add(fingerprint)
        rows.append({
            "text": {"title": title, "body": body},
            "meta": {
                "id": item["id"],
                "number": int(url_match.group(1)),
                "url": item["html_url"],
                "repo": REPO,
                "created_at": item["created_at"],
                "category": category,
                "labels": item["labels"],
            },
        })
    return rows, dropped


def month_windows(start, end):
    year, month = map(int, start.split("-"))
    last_year, last_month = map(int, end.split("-"))
    while (year, month) <= (last_year, last_month):
        days = calendar.monthrange(year, month)[1]
        yield f"{year:04d}-{month:02d}-01", f"{year:04d}-{month:02d}-{days:02d}"
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def search_query(label, first_day, last_day):
    # Other target labels are excluded in the query already; normalize()
    # checks again because labels can change between query and download.
    others = " ".join(f'-label:"{other}"' for other in LABEL_TO_CATEGORY if other != label)
    return f'repo:{REPO} is:issue label:"{label}" {others} created:{first_day}..{last_day}'


def github_search(params, max_attempts=4, max_wait=120):
    """Call the Search API once, honouring rate-limit headers with bounded retries."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "github-issue-sorter",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = Request("https://api.github.com/search/issues?" + urlencode(params), headers=headers)
    for attempt in range(1, max_attempts + 1):
        try:
            with urlopen(request, timeout=30) as response:
                payload = json.load(response)
                remaining = int(response.headers.get("X-RateLimit-Remaining", 1))
                reset = float(response.headers.get("X-RateLimit-Reset", 0))
            if remaining == 0:
                # Wait proactively so the next call does not fail.
                time.sleep(min(max_wait, max(0, reset - time.time()) + 1))
            if payload.get("incomplete_results"):
                raise RuntimeError("GitHub returned incomplete search results (timeout on their side).")
            return payload
        except HTTPError as error:
            retryable = error.code in (403, 429, 500, 502, 503)
            if not retryable or attempt == max_attempts:
                raise RuntimeError(f"GitHub API returned HTTP {error.code} after {attempt} attempt(s). "
                                   "Check the network, set GITHUB_TOKEN, or retry later.") from error
            wait = float(error.headers.get("Retry-After") or 0)
            if not wait and error.headers.get("X-RateLimit-Remaining") == "0":
                wait = float(error.headers.get("X-RateLimit-Reset", 0)) - time.time() + 1
            wait = max(wait, 2 ** attempt)
            if wait > max_wait:
                raise RuntimeError(f"Rate limit reached. Retry in about {int(wait)} seconds.") from error
            print(f"  HTTP {error.code}, waiting {int(wait)}s (attempt {attempt}/{max_attempts})", file=sys.stderr)
            time.sleep(wait)
        except URLError as error:
            if attempt == max_attempts:
                raise RuntimeError(f"Network error: {error.reason}") from error
            time.sleep(2 ** attempt)


def slim(item):
    """Keep only fields we need. User names and avatars are not stored."""
    kept = {key: item.get(key) for key in ("id", "number", "html_url", "title", "body", "created_at", "state")}
    kept["labels"] = [label["name"] for label in item.get("labels", [])]
    if "pull_request" in item:
        kept["pull_request"] = True
    return kept


def download(start, end, limit):
    """Fetch up to `limit` issues per label and calendar month (oldest first)."""
    if not 1 <= limit <= SEARCH_RESULT_CAP:
        raise ValueError(f"--limit must be between 1 and {SEARCH_RESULT_CAP}")
    items, natural_counts = [], {}
    for first_day, last_day in month_windows(start, end):
        month = first_day[:7]
        natural_counts[month] = {}
        for label in LABEL_TO_CATEGORY:
            per_page, page, fetched = min(limit, 100), 1, 0
            while fetched < limit:
                payload = github_search({"q": search_query(label, first_day, last_day), "sort": "created",
                                         "order": "asc", "per_page": per_page, "page": page})
                if page == 1:
                    natural_counts[month][LABEL_TO_CATEGORY[label]] = payload["total_count"]
                batch = payload["items"][: limit - fetched]
                items.extend(slim(item) for item in batch)
                fetched += len(batch)
                if len(payload["items"]) < per_page or page * per_page >= SEARCH_RESULT_CAP:
                    break
                page += 1
        print(f"  {month}: {natural_counts[month]}", file=sys.stderr)
    return items, natural_counts


def write_atomically(path, text):
    """Write next to the target first, so a failed run keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def load_dataset(path=DATASET_PATH):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def dataset_fingerprint(path=DATASET_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=DEFAULT_START, help="first month, YYYY-MM")
    parser.add_argument("--end", default=DEFAULT_END, help="last month, YYYY-MM")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="max issues per label and month")
    parser.add_argument("--from-raw", action="store_true", help=f"rebuild from {RAW_PATH} without network")
    args = parser.parse_args(argv)
    try:
        if args.from_raw:
            cached = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            items = [json.loads(line) for line in RAW_PATH.read_text(encoding="utf-8").splitlines()]
            natural_counts, query = cached["natural_counts_per_month"], cached["query"]
        else:
            print(f"Downloading {REPO} issues {args.start}..{args.end}, up to {args.limit} per label and month",
                  file=sys.stderr)
            items, natural_counts = download(args.start, args.end, args.limit)
            query = {"start_month": args.start, "end_month": args.end, "limit_per_label_and_month": args.limit,
                     "order": "created ascending within each month", "source": "GitHub REST Search API"}
        rows, dropped = normalize(items)
        if not rows:
            raise ValueError("No usable issues found; the existing dataset was left unchanged.")
        if not args.from_raw:
            write_atomically(RAW_PATH, "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
        write_atomically(DATASET_PATH, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        sample_counts = Counter(row["meta"]["category"] for row in rows)
        natural_totals = Counter()
        for counts in natural_counts.values():
            natural_totals.update(counts)
        manifest = {
            "repository": REPO,
            "label_to_category": LABEL_TO_CATEGORY,
            "query": query,
            "imported_at": cached["imported_at"] if args.from_raw else datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "filters": ["issues only (is:issue, pull requests dropped)",
                        "exactly one target label (others excluded in query and checked again)",
                        "unique issue id", "unique cleaned text", "non-empty cleaned title"],
            "downloaded_items": len(items),
            "dropped": dict(dropped),
            "rows": len(rows),
            "sample_class_counts": {c: sample_counts[c] for c in CATEGORIES},
            "natural_class_counts_in_window": {c: natural_totals[c] for c in CATEGORIES},
            "natural_counts_per_month": natural_counts,
            "created_at_range": [rows[0]["meta"]["created_at"], rows[-1]["meta"]["created_at"]],
            "dataset_sha256": dataset_fingerprint(),
        }
        write_atomically(MANIFEST_PATH, json.dumps(manifest, indent=2))
        write_atomically(REPORT_MANIFEST_PATH, json.dumps(manifest, indent=2))
        print(f"Saved {len(rows)} issues to {DATASET_PATH}: {manifest['sample_class_counts']}")
        print(f"Dropped: {dict(dropped)}")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Import failed: {error}\nAny existing dataset in {DATA_DIR}/ was left unchanged.\n")


if __name__ == "__main__":
    main()
