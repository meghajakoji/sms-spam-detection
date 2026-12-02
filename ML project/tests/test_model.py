import tempfile
import unittest
from pathlib import Path

from sms_spam.model import classify, load_dataset, load_model, train_model


class ModelTests(unittest.TestCase):
    def test_trains_saves_and_classifies_advisorially(self):
        csv_path = Path(__file__).parent.parent / "data" / "sms.csv"
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "nested" / "model.joblib"
            metrics = train_model(csv_path, model_path)
            self.assertTrue(model_path.is_file())
            self.assertIsNotNone(metrics["accuracy"])

            model = load_model(model_path)
            spam_result = classify(model, ["Claim your free cash prize now"])[0]
            ham_result = classify(model, ["Are we still meeting for lunch?"])[0]
            self.assertEqual(spam_result["label"], "spam")
            self.assertEqual(ham_result["label"], "ham")
            self.assertGreaterEqual(spam_result["confidence"], 0.0)
            self.assertLessEqual(spam_result["confidence"], 1.0)

    def test_rejects_csv_without_required_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "bad.csv"
            csv_path.write_text("message\nhello\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required"):
                load_dataset(csv_path)


if __name__ == "__main__":
    unittest.main()
