import unittest

from features import extract_features


EXPECTED_FEATURES = {
    "vpa_length",
    "local_length",
    "handle_length",
    "digit_count",
    "digit_ratio",
    "special_char_count",
    "uppercase_count",
    "has_hyphen_in_local",
    "has_official_keyword",
    "is_qr_pattern",
    "handle_is_known",
    "handle_has_digits",
    "handle_has_hyphen",
    "has_suspicious_keyword",
    "suspicious_part_count",
    "local_is_all_digits",
    "local_very_long",
    "local_very_short",
    "consecutive_digits",
    "max_trusted_similarity",
    "is_close_to_trusted",
    "local_entropy",
}


class FeatureExtractionTests(unittest.TestCase):
    def test_valid_vpa_returns_all_features(self):
        features = extract_features("rahul@oksbi")

        self.assertIsNotNone(features)
        self.assertEqual(set(features), EXPECTED_FEATURES)
        self.assertEqual(features["handle_is_known"], 1)
        self.assertEqual(features["local_length"], 5)
        self.assertEqual(features["local_is_all_digits"], 0)

    def test_missing_separator_returns_none(self):
        self.assertIsNone(extract_features("rahuloksbi"))

    def test_suspicious_keyword_is_detected(self):
        features = extract_features("kyc-update@oksbi")

        self.assertIsNotNone(features)
        self.assertEqual(features["has_suspicious_keyword"], 1)
        self.assertGreater(features["suspicious_part_count"], 0)
        self.assertEqual(features["has_hyphen_in_local"], 1)

    def test_typosquatted_handle_is_not_known(self):
        features = extract_features("sbi@oksb1")

        self.assertIsNotNone(features)
        self.assertEqual(features["handle_is_known"], 0)
        self.assertEqual(features["handle_has_digits"], 1)

    def test_input_is_lowercased_and_trimmed(self):
        features = extract_features("  RAHUL@OKSBI  ")

        self.assertIsNotNone(features)
        self.assertEqual(features["handle_is_known"], 1)
        self.assertEqual(features["uppercase_count"], 0)

    def test_phone_style_local_part(self):
        features = extract_features("9876543210@ybl")

        self.assertIsNotNone(features)
        self.assertEqual(features["local_is_all_digits"], 1)
        self.assertEqual(features["consecutive_digits"], 10)
        self.assertGreater(features["digit_ratio"], 0.9)


if __name__ == "__main__":
    unittest.main()
