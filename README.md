# GitHub Issue Sorter

A small local web app that gives a **first triage suggestion** for a new GitHub issue: it predicts whether the issue is a **Bug**, a **Feature Request** or a **Question**, and lists up to three **similar historical issues** with links to the originals on GitHub.

It was trained and evaluated on 2,684 real, labeled issues from [microsoft/vscode](https://github.com/microsoft/vscode/issues). It uses TF-IDF and logistic regression (scikit-learn), runs in Flask, and needs no GitHub account, API key or internet connection once the model is trained.

![Screenshot of the running app analyzing a VS Code issue](docs/screenshot.jpg)

## Example

Input: a real issue from the held-out test period, [microsoft/vscode#239467](https://github.com/microsoft/vscode/issues/239467), which the model never saw during training. I picked it because it is easy to read, so it is not a representative example.

> **Title:** Git - commit & push asks to select a repository
> **Description:** Steps to Reproduce: 1. Launch VS Code Insiders 2. Open a folder/workspace that contains multiple git repositories 3. Open a file, make a change and pick "Commit & Push" …

Output of the app (see screenshot):

| | |
|---|---|
| Predicted category | **Bug** (model estimate 91%; historical label: `bug`) |
| Similar issues | [SCM - Commit & Push fails with Actual command not found](https://github.com/microsoft/vscode/issues/199746) (Bug, similarity 0.35)<br>[Git - invalid branch protection breaks repository discovery](https://github.com/microsoft/vscode/issues/179153) (Bug, similarity 0.26) |

## Quickstart

Tested with **Python 3.13.18** on macOS. Exact package versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/Jakob067/github-issue-sorter.git
cd github-issue-sorter
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# 1. Download the issues (about 4 minutes; GITHUB_TOKEN is optional, see below)
python -m sorter.dataset
# 2. Train: fit 4 variants on the training period, keep the best on validation
python -m sorter.training train
# 3. Evaluate once on the held-out test period -> reports/evaluation.json
python -m sorter.training evaluate
# 4. Start the web app
flask --app sorter.web run --port 5001
```

Open <http://127.0.0.1:5001>. Port 5001 is used because macOS reserves 5000 for AirPlay.

Optional: `export GITHUB_TOKEN=...` (any classic or fine-grained token, no scopes needed) raises the GitHub search limit from 10 to 30 requests per minute. The token is only read from the environment and never printed or stored. Without it, the import still works but takes longer.

Run the tests (offline, no token needed, under a second):

```bash
python -m pytest
```

## Data

| | |
|---|---|
| Source | Public issues of [microsoft/vscode](https://github.com/microsoft/vscode) via the GitHub REST Search API |
| Period | Issues created 2023-01-01 to 2025-06-30 |
| Imported | 2026-11-26 (labels and texts can change on GitHub later) |
| Label mapping | `bug` → Bug, `feature-request` → Feature Request, `*question` → Question (exact names, including the `*`) |
| Sample size | 2,684 issues: 900 Bug, 900 Feature Request, 884 Question |
| Natural counts in the same period | 9,769 Bug, 5,587 Feature Request, 1,529 Question (`total_count` from the same queries) |

**Why VS Code.** It uses all three labels consistently in every month of the period. It has no GitHub Discussions, so support questions stay in the issue tracker. It has enough issues for a few thousand examples from one well-understood source. The code is MIT-licensed; the issue texts belong to their authors. Only titles, bodies, labels, dates and links are stored locally. No user names are stored, and nothing raw is committed.

**What `*question` means.** VS Code triagers apply `*question` when an issue turns out to be a usage question rather than a bug or a request, and usually close it with a pointer to Stack Overflow. The label therefore records a triage decision. It does not always match the wording, which matters for the errors below.

**How the sample was drawn.** For each calendar month and each label, the importer takes the **first 30 issues created that month** (oldest first), and leaves out issues that carry another target label. This produces an almost **balanced** sample (Question has fewer in months with fewer than 30 questions). The natural distribution is very different: about 58% Bug, 33% Feature Request and 9% Question. Because bugs and feature requests are taken from the first days of each month while questions often span the whole month, the sample is not a uniform random draw either.

**Filters:** issues only (`is:issue`, plus a check for pull requests), exactly one target label (extra labels such as `good first issue` are fine), each issue ID only once, no two issues with identical cleaned text, and no issue whose title is empty after cleaning. Missing descriptions are allowed. In this run no issue had to be dropped. A check of the cleaned texts found no test issue with a near-copy (cosine ≥ 0.9) among the training issues.

`reports/dataset_manifest.json` records the query parameters, import date, filters, class counts per month (sample and natural) and a SHA-256 fingerprint of the dataset file. The raw download and the dataset stay in the git-ignored `data/` folder. `python -m sorter.dataset --from-raw` rebuilds the dataset from that cache without network access. If an import fails, an existing dataset is left untouched, because files are written to a temporary file first and only then renamed.

## Text cleaning and data leakage

Only the **title and body** go into the model. ID, URL, dates, labels, state and author are stored under a separate `meta` key and never become features. The same function, `sorter/preprocessing.py::clean_issue_text`, is used for training, evaluation and the web app.

I read real issues of all three classes before writing the rules, and looked for tokens that were heavily skewed toward one class after cleaning. What gets removed and why:

| Pattern | Why it is removed |
|---|---|
| HTML comments, e.g. `<!-- Do Not Delete This! feature_request_template -->` | Template instructions. The template name names the class directly. |
| `Issue Type: <b>Bug</b>` / `Type: <b>Feature Request</b>` | Form field from the built-in issue reporter (a direct label leak). |
| `<details>` blocks (System Info, Extensions, A/B Experiments) | Generated by the issue reporter; they describe the machine, not the problem. |
| Web reporter footer `User Agent: Mozilla/5.0 …` / `Embedder: codespaces` and the placeholder `ADD ISSUE DESCRIPTION HERE` | Found on 101 Questions but only 6 other issues. Left in, the model would learn "browser footer ⇒ Question". |
| Lines such as `VS Code version:`, `OS version:`, `Version:`, `Commit:`, `Electron:`, `Steps to Reproduce:` | Template headings and pasted "About" blocks. |
| Title prefixes `[Bug]`, `Feature request:`, `(Question)` | They state the answer. |
| URLs, images, Markdown and HTML tag syntax | Noise tokens. Link texts and the words inside tags are kept. |

**Kept on purpose:** natural words like "bug", "error", "would be nice", code blocks and stack traces. A real error message is a legitimate signal that someone is reporting a bug.

Before → after (a self-written example in the style of the VS Code bug template):

```text
[Bug] Terminal freezes after resizing the panel
<!-- ⚠️⚠️ Do Not Delete This! bug_report_template ⚠️⚠️ -->
Does this issue occur when all extensions are disabled?: Yes
- VS Code Version: 1.96.2
- OS Version: Windows 11

Steps to Reproduce:
1. Open the integrated terminal
2. Drag the panel border quickly
3. The terminal stops responding: `Error: ptyHost timed out`
```

```text
Terminal freezes after resizing the panel 1. Open the integrated terminal 2. Drag the panel border quickly 3. The terminal stops responding: Error: ptyHost timed out
```

**Evaluation leakage** is prevented by the time split below. The TF-IDF vocabulary and IDF weights are fitted on training texts only, because they are part of the pipeline. The similar-issue index contains training issues only. The test period was used once, after the variants, split boundaries and similarity threshold had been fixed.

## Model and evaluation

* **Pipeline:** `TfidfVectorizer(lowercase, strip_accents="unicode", min_df=2, max_df=0.9, sublinear_tf=True)` → `LogisticRegression(lbfgs, max_iter=2000, random_state=42)`
* **Time-based split.** The tool is meant for *future* issues, so it is evaluated on issues newer than everything it learned from:

| Split | Created | Bug | Feature Request | Question |
|---|---|---:|---:|---:|
| Train | 2023-01-01 – 2024-06-30 | 540 | 540 | 540 |
| Validation | 2024-07-01 – 2024-12-31 | 180 | 180 | 180 |
| Test | 2025-01-01 – 2025-06-30 | 180 | 180 | 164 |

* **Model selection:** four variants are scored on validation by **macro-F1**, which weighs all three classes equally. On a tie the simpler variant (listed first) wins.

| n-grams | C | Validation macro-F1 |
|---|---:|---:|
| 1 | 1.0 | 0.736 |
| 1 | 4.0 | 0.723 |
| 1–2 | 1.0 | 0.739 |
| **1–2** | **4.0** | **0.745** (selected) |

* **Baseline:** always predict the most frequent training class. All three are equally frequent in the training data, so scikit-learn picks the first in sorted order, **Bug**.

### Test results (2025-H1, 524 issues)

| | Macro-F1 | Accuracy |
|---|---:|---:|
| Majority baseline | 0.171 | 0.344 |
| **TF-IDF + logistic regression** | **0.762** | **0.763** |

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Bug | 0.757 | 0.728 | 0.742 | 180 |
| Feature Request | 0.754 | 0.850 | 0.799 | 180 |
| Question | 0.784 | 0.707 | 0.744 | 164 |

Baseline per class: Bug P 0.344 / R 1.000 / F1 0.511; Feature Request and Question 0 / 0 / 0.

Confusion matrix of the model (rows = **true** category, columns = **predicted** category):

| true \ predicted | Bug | Feature Request | Question |
|---|---:|---:|---:|
| **Bug** | **131** | 23 | 26 |
| **Feature Request** | 21 | **153** | 6 |
| **Question** | 21 | 27 | **116** |

**Interpretation.**
* Feature requests are the easiest class (recall 0.85). Their wording is distinctive: "would be nice", "ability to", "allow", "support".
* The most frequent single mistakes are *Question predicted as Feature Request* (27) and *Bug predicted as Question* (26).
* For Question, recall (0.71) is lower than precision (0.78). On this balanced test set the model therefore *misses* more real questions (48 of 164) than it *wrongly calls* other issues questions (32).
* **In a real issue stream this changes.** Only about 6% of issues in the test months were labeled `*question`. Applying the measured per-class rates to the natural class mix gives an *estimated* Question precision of only **0.31**: about two out of three "Question" predictions would be wrong. Estimated macro-F1 drops to 0.68 (`model_reweighted_to_natural_mix` in `reports/evaluation.json`). This is a calculation from the measured confusion rates, not a separate measurement. The cause is the balanced training sample. A production version would need a natural-distribution training set or adjusted class priors.

### Analyzed misclassifications (test set)

The causes below are **my interpretation** of the text. The model's internal reasons are not known for certain.

1. [#246650 "History Feature"](https://github.com/microsoft/vscode/issues/246650), labeled **Question**, predicted **Feature Request** (estimate 0.95). The text has the form of a feature request ("It would be nice to have forward & backward buttons like browser"). VS Code already has *Go Back / Go Forward*, which plausibly explains why triagers labeled it `*question`. The label reflects the answer, not the wording, so a text-only model cannot get this right.
2. [#237345 "Git - remote name should be considered when checking out a branch"](https://github.com/microsoft/vscode/issues/237345), labeled **Bug**, predicted **Feature Request** (0.85). The author writes "should be considered" and "please correct me if this is something that's already possible". That is request-style language for behavior the maintainers treated as a bug. Whether something is a bug or a missing feature is partly a product decision.
3. [#237144 "Unable to execute Python code with input function in VS Code in Python notebook"](https://github.com/microsoft/vscode/issues/237144), labeled **Bug**, predicted **Question** (0.88). The author wrote the whole description *inside* the template's HTML comments, which GitHub hides and the cleaning removes, so the model saw only the title. "Unable to … in VS Code" is typical of help requests, and the hidden text even ends with "could you please help?". The issue also carries `info-needed`.

**Known limitation found during error analysis:** the title prefix `[FR]` (for example [#239909](https://github.com/microsoft/vscode/issues/239909)) is not removed by the cleaning rules. I did not change the rules after looking at test errors, because that would tune the model on the test set. It belongs in the next iteration, with a new validation/test cycle.

## Similar issues

The query is cleaned the same way and transformed with the same fitted TF-IDF vectorizer. It is then compared to all **training** issues by cosine similarity (TF-IDF rows are L2-normalized, so a dot product is enough). Results are sorted by score and limited to **3**. Duplicate IDs and identical titles are skipped. Anything below **0.2** is not shown, and if nothing passes, the app says so instead of filling the list.

**Threshold.** 0.2 is a heuristic, not a tuned value: there are no human relevance judgments. I picked it with `python -m sorter.training retrieval-check` on the 540 validation issues. The median best score is 0.19, and 42% of validation queries get at least one hit at 0.2. Hits below 0.2 were almost always unrelated. In a random sample of 12 queries whose best hit scored 0.2–0.3, roughly half shared the actual topic (e.g. "folding in chat code blocks" → "markdown code blocks in chat"). The other half only shared words.

Manual checks:
* *Works:* the example above. "Commit & Push asks to select a repository" finds "Commit & Push fails…", the same feature with a different cause.
* *Only word overlap:* "Breadcrumbs flicker when hovering over symbols" → "Native hover in search input" (0.28). "Remote SSH extension cannot connect after update" → "Can't connect mysql server xampp" (0.28).
* *No hits:* "Printing a file from the editor" → empty list with the message "No sufficiently similar historical issue was found".

The score measures shared vocabulary. It is **not** the classification probability, and the results are labeled "Similar issues", not duplicates: there is no verified duplicate detection.

## Limits

* **One repository.** The results say how well the model sorts *later issues of VS Code*. Other projects use other words, templates and label conventions (`type: bug`, `kind/feature`, questions in Discussions), so the numbers do not transfer without retraining and re-evaluation.
* **Balanced sample.** The reported metrics are for a near-balanced test set. On the real issue mix, Question precision would be much lower (see above).
* **Label noise.** `*question` and `bug` are triage outcomes. Some issues are labeled by their resolution rather than their wording.
* **Language.** Trained on English issues. For text with no known words, the app shows "No language signal" instead of a category.
* **Model estimates** in the UI are the logistic regression's probabilities. They are not calibrated or verified.
* **Input limits.** Titles up to 256 characters (GitHub's limit). Descriptions are analyzed up to 20,000 characters (longer ones are cut, with a note). Requests above 200 KB are rejected.
* **Security.** All user and GitHub text is rendered with Jinja's default escaping. Links are rebuilt from stored issue numbers. The model file is loaded with joblib/pickle, so only load `artifacts/model.joblib` files you created yourself with the training command.

## Tests

`python -m pytest` runs 41 offline tests: exact label mapping; exclusion of pull requests, conflicting labels and copies; missing descriptions; template-leak removal that keeps natural language; time-ordered splits without shared IDs; a training vocabulary that sees no validation/test words; prediction on a small fixture; save/load of the model; at most three unique similar issues taken from training only; empty results for unknown words; Flask start page, valid analysis, invalid input, missing model; HTML escaping of user input and of issue titles; oversized requests; and that a failed import keeps the old dataset.

## Project structure

```text
sorter/
  dataset.py        import, label mapping, filters, manifest  (python -m sorter.dataset)
  preprocessing.py  shared text cleaning
  training.py       time split, model selection, evaluation  (python -m sorter.training …)
  inference.py      load model, classify, find similar issues (used by app and tests)
  web.py            Flask app                                 (flask --app sorter.web run)
  templates/, static/
tests/              pytest suite with a hand-written fixture
reports/            evaluation.json, dataset_manifest.json (small, committed)
data/, artifacts/   downloaded issues and trained model (git-ignored)
```

## Sources

* Issues: [github.com/microsoft/vscode/issues](https://github.com/microsoft/vscode/issues). Every example in this README links to its original issue.
* [GitHub REST API: search issues](https://docs.github.com/en/rest/search/search#search-issues-and-pull-requests) (at most 1,000 results per query and rate limits, which is why the importer queries month by month)
* [scikit-learn](https://scikit-learn.org/) `TfidfVectorizer`, `LogisticRegression`, `DummyClassifier`, `classification_report`
