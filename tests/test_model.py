import unittest
from sorter.model import CLASSES, split, train


def fixture():
    return [dict(title=f"{c} sample {i}", body=c, meta=dict(month=m, category=c, url=str(i)))
            for m in ("2022-01", "2023-07", "2024-01") for c in CLASSES for i in range(5)]


class ModelTests(unittest.TestCase):
    def test_split_and_predict(self):
        rows = fixture()
        groups = split(rows)
        self.assertEqual([g[0]["meta"]["month"] for g in groups], ["2022-01","2023-07","2024-01"])
        bundle = train(rows)
        self.assertEqual(bundle["model"].predict(["feature request"])[0], "Feature Request")
        self.assertEqual({r["month"] for r in bundle["history"]}, {"2022-01"})
