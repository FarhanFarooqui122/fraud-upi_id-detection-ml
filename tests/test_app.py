import unittest

import joblib

from app import FEATURE_COLUMNS_PATH, predict_upi_fraud


class InputValidationTests(unittest.TestCase):
    def test_non_string_input_is_blocked(self):
        result = predict_upi_fraud(None)

        self.assertEqual(result["risk_score"], 100)
        self.assertEqual(result["top_signal"], "invalid_type")

    def test_empty_input_is_blocked(self):
        result = predict_upi_fraud("   ")

        self.assertEqual(result["risk_score"], 100)
        self.assertEqual(result["top_signal"], "empty_input")

    def test_missing_separator_is_blocked(self):
        result = predict_upi_fraud("rahuloksbi")

        self.assertEqual(result["risk_score"], 100)
        self.assertEqual(result["top_signal"], "missing_or_multiple_@")

    def test_multiple_separators_are_blocked(self):
        result = predict_upi_fraud("rahul@oksbi@extra")

        self.assertEqual(result["risk_score"], 100)
        self.assertEqual(result["top_signal"], "missing_or_multiple_@")

    def test_empty_local_part_is_blocked(self):
        result = predict_upi_fraud("@oksbi")

        self.assertEqual(result["risk_score"], 100)
        self.assertEqual(result["top_signal"], "empty_local_or_handle")

    def test_short_local_part_is_blocked(self):
        result = predict_upi_fraud("ab@oksbi")

        self.assertEqual(result["risk_score"], 85)
        self.assertEqual(result["top_signal"], "local_very_short")

    def test_whitespace_is_blocked(self):
        result = predict_upi_fraud("rahul @oksbi")

        self.assertEqual(result["risk_score"], 100)
        self.assertEqual(result["top_signal"], "whitespace_in_vpa")


class ModelPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.columns = joblib.load(FEATURE_COLUMNS_PATH)

    def test_legitimate_vpa_returns_a_scored_result(self):
        result = predict_upi_fraud("rahul@oksbi")

        self.assertEqual(result["upi_id"], "rahul@oksbi")
        self.assertIn(result["risk_level"], {"LOW ✅", "MEDIUM ⚠️", "HIGH 🚨"})
        self.assertGreaterEqual(result["risk_score"], 0)
        self.assertLessEqual(result["risk_score"], 100)
        self.assertIn(result["top_signal"], self.columns)

    def test_suspicious_vpa_returns_a_scored_result(self):
        result = predict_upi_fraud("kyc-update@oksbi")

        self.assertIn(result["risk_level"], {"LOW ✅", "MEDIUM ⚠️", "HIGH 🚨"})
        self.assertGreaterEqual(result["risk_score"], 0)
        self.assertLessEqual(result["risk_score"], 100)
        self.assertIn(result["top_signal"], self.columns)


if __name__ == "__main__":
    unittest.main()
