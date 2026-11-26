"""Cosine retrieval over the L2-normalized training TF-IDF vectors."""
def similar(bundle, query, threshold=0.15):
    vector = bundle["model"].named_steps["vectors"].transform([query])
    scores = (bundle["matrix"] @ vector.T).toarray().ravel()
    hits, seen = [], set()
    for i in scores.argsort()[::-1]:
        if scores[i] < threshold or len(hits) == 3:
            break
        row = bundle["history"][i]
        key = row["title"].casefold()
        if key not in seen and row["url"] not in seen:
            hits.append(row)
            seen.update((key, row["url"]))
    return hits
