import unittest

from src.data.normalize_input import normalize_for_detection


class NormalizeInputTests(unittest.TestCase):
    def test_normalizes_tokens_without_changing_quoted_content(self):
        payload = " SELECT  'Keep  -- this', [SELECT] /* note */ FROM Inventory "
        sample = normalize_for_detection(payload, label=0, sqlite_text=True)
        self.assertEqual(sample.payload, payload)
        self.assertEqual(sample.label, 0)
        self.assertEqual(sample.normalized_payload, "select 'Keep  -- this', [SELECT] from Inventory")
        self.assertEqual([step.status for step in sample.steps], ["skipped", "changed", "changed", "changed"])

    def test_decodes_once_and_preserves_plus(self):
        sample = normalize_for_detection("C%2B+guide%2520", label=1, url_encoded=True)
        self.assertEqual(sample.normalized_payload, "C++guide%20")
        self.assertEqual(sample.label, 1)

    def test_skips_malformed_or_context_free_input(self):
        cases = (
            ("category%ZZ", {"url_encoded": True}),
            ("category%FF", {"url_encoded": True}),
            ("SELECT 'unfinished", {"sqlite_text": True}),
            ("SELECT /* unfinished", {"sqlite_text": True}),
            ("SELECT  an item", {}),
        )
        for payload, context in cases:
            with self.subTest(payload=payload):
                sample = normalize_for_detection(payload, label=0, **context)
                self.assertEqual(sample.normalized_payload, payload)
                self.assertTrue(all(step.status == "skipped" for step in sample.steps))

    def test_records_valid_unchanged_text(self):
        sample = normalize_for_detection("select 1", label=0, sqlite_text=True)
        self.assertEqual([step.status for step in sample.steps], ["skipped", "unchanged", "unchanged", "unchanged"])


if __name__ == "__main__":
    unittest.main()
