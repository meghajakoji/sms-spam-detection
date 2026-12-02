import unittest

from sms_spam.preprocessing import normalize_text, tokenize_and_stem


class PreprocessingTests(unittest.TestCase):
    def test_normalizes_case_and_replaces_urls_and_emails(self):
        normalized = normalize_text("Visit HTTPS://example.com or email A@b.com!")
        self.assertIn("urltoken", normalized)
        self.assertIn("emailtoken", normalized)
        self.assertEqual(normalized, normalized.lower())
        self.assertNotIn("example.com", normalized)
        self.assertNotIn("!", normalized)

    def test_filters_stopwords_and_stems_words(self):
        tokens = tokenize_and_stem("The players were running quickly")
        self.assertNotIn("the", tokens)
        self.assertIn("player", tokens)
        self.assertIn("run", tokens)


if __name__ == "__main__":
    unittest.main()
