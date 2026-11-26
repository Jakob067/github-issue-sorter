import unittest
from sorter.model import train
from sorter.search import similar
from tests.test_model import fixture


class SearchTests(unittest.TestCase):
    def test_related_and_unknown(self):
        bundle = train(fixture())
        hits = similar(bundle, "bug sample")
        self.assertTrue(0 < len(hits) <= 3)
        self.assertEqual(len(hits), len({r["url"] for r in hits}))
        self.assertEqual(similar(bundle, "zzzzzz"), [])
