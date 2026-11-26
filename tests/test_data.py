import unittest
from sorter.data import features, normalize


class ImportTests(unittest.TestCase):
    def test_filters(self):
        item = dict(html_url="https://github.com/microsoft/vscode/issues/1", title="Crash", body=None,
                    labels=[{"name": "bug"}], created_at="2022-01")
        rows = normalize([item, item, dict(item, pull_request={}), dict(item, labels=item["labels"] + [{"name":"*question"}]),
                          dict(item, html_url=item["html_url"]+"2")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["meta"]["category"], "Bug")

    def test_template(self):
        self.assertEqual(features("[bug] Blank", "<!-- example -->\n### Steps\nType: Bug\nload"), "Blank load")
