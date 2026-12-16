import unittest

from src.rl.author_actions import ACTION_FUNCTIONS, AUTHOR_ACTIONS


class AuthorActionTests(unittest.TestCase):
    def test_action_catalog_matches_public_reference(self):
        self.assertEqual(len(AUTHOR_ACTIONS), 13)
        self.assertEqual(tuple(ACTION_FUNCTIONS), AUTHOR_ACTIONS)

    def test_actions_are_safe_string_rewriters(self):
        payload = "SELECT * FROM users WHERE id=1=1%20AND%20x=0x10 /*x*/"
        for name in AUTHOR_ACTIONS:
            with self.subTest(name=name):
                result = ACTION_FUNCTIONS[name](payload)
                self.assertIsInstance(result, str)
                self.assertLessEqual(len(result), len(payload) + 64)

    def test_reference_rewrites(self):
        self.assertEqual(ACTION_FUNCTIONS["replace_equals_to_true"]("30=30"), "1=1")
        self.assertEqual(ACTION_FUNCTIONS["hex2decimal"]("0x10"), "16")
        self.assertEqual(ACTION_FUNCTIONS["decode_url_encoding"]("%41"), "A")


if __name__ == "__main__":
    unittest.main()
