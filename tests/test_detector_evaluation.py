import unittest
import pandas as pd

from detector_evaluation import DetectorEvaluation, analyze_thresholds


class TestDetectorEvaluation(unittest.TestCase):
    """Test the DetectorEvaluation class and its methods."""

    def setUp(self):
        """Create sample research records for testing."""

        # Create a small DataFrame with known classification labels.
        self.records = pd.DataFrame({
            "recording_id": ["A", "B", "C", "D", "E", "F"],
            "codec": [
                "nocodec", "nocodec", "nocodec",

                "low_mp3", "low_mp3", "low_mp3",
            ],
            "actual_label": [
                "bonafide", "spoof", "spoof",
                "bonafide", "spoof", "spoof"
            ],
            "score": [2.0, -3.0, 1.0, -1.0, -2.0, 0.0]
        })

        # Create a detector evaluation object for testing.
        self.evaluation = DetectorEvaluation(
            self.records,
            "Test Detector",
            0.0
        )

    def test_predict_labels(self):
        """Verify that recording labels are predicted correctly."""

        # Define the expected classification labels.
        expected = [
            "bonafide", "spoof", "bonafide",
            "spoof", "spoof", "bonafide",
        ]

        # Generate predicted classification labels.
        actual = self.evaluation.predict_labels()

        # Verify that the predicted labels match the expected labels.
        self.assertEqual(actual.tolist(), expected)

    def test_calculate_error_rates(self):
        """Verify that error rates are calculated correctly."""

        # Calculate the error rates using the sample records.
        results = self.evaluation.calculate_error_rates()

        # Verify the expected false-positive rate.
        self.assertEqual(results["false_positive_rate"], 50.0)

        # Verify the expected false-negative rate.
        self.assertEqual(results["false_negative_rate"], 50.0)

    def test_error_rates_no_bonafide(self):
        """Verify that missing authentic recordings raise ValueError."""

        # Select only spoofed recordings.
        spoof_records = self.records[
            self.records["actual_label"] == "spoof"
            ]

        # Create an evaluation object containing only spoofed records.
        evaluation = DetectorEvaluation(
            spoof_records,
            "Test Detector",
            0.0
        )

        # Verify that the method raises the expected exception.
        with self.assertRaises(ValueError):
            evaluation.calculate_error_rates()

    def test_error_rates_no_spoof(self):
        """Verify that missing spoofed recordings raise ValueError."""

        # Select only authentic recordings.
        bonafide_records = self.records[
            self.records["actual_label"] == "bonafide"
            ]

        # Create an evaluation object containing only authentic records.
        evaluation = DetectorEvaluation(
            bonafide_records,
            "Test Detector",
            0.0
        )

        # Verify that the method raises the expected exception.
        with self.assertRaises(ValueError):
            evaluation.calculate_error_rates()

    def test_constructor(self):
        """Verify that the constructor stores the supplied attributes."""

        # Verify the stored detector name.
        self.assertEqual(
            self.evaluation.model_name,
            "Test Detector"
        )

        # Verify the stored classification threshold.
        self.assertEqual(self.evaluation.threshold, 0.0)

        # Verify that the research DataFrame is stored correctly.
        self.assertTrue(
            self.evaluation.records.equals(self.records)
        )

    def test_compare_codecs(self):
        """Verify that codec comparison results are correct."""

        # Generate the codec comparison results.
        results = self.evaluation.compare_codecs()

        # Verify that two codec groups are returned.
        self.assertEqual(len(results), 2)

        # Verify the number of missed detections per codec.
        self.assertEqual(
            results["missed_spoof"].tolist(),
            [1, 1]
        )

        # Verify the expected false-negative rates.
        self.assertEqual(
            results["false_negative_rate"].tolist(),
            [50.0, 50.0]
        )

        # Verify that both codec names are returned.
        self.assertEqual(
            results["codec"].tolist(),
            ["low_mp3", "nocodec"]
        )

    def test_compare_codecs_no_spoof(self):
        """Verify that missing spoofed recordings raise ValueError."""

        # Select only authentic recordings
        bonafide_records = self.records[
            self.records["actual_label"] == "bonafide"
            ]

        # Create an evaluation object without spoofed recordings.
        evaluation = DetectorEvaluation(
            bonafide_records,
            "Test Detector",
            0.0
        )

        # Verify that the method raises the expected exception.
        with self.assertRaises(ValueError):
            evaluation.compare_codecs()

    def test_threshold_boundary_values(self):
        """Verify predictions immediately around the threshold."""

        # Create scores below, equal to, and above the threshold.
        records = pd.DataFrame({
            "score": [-0.0001, 0.0, 0.0001]
        })

        # Create an evaluation object with a threshold of zero.
        evaluation = DetectorEvaluation(
            records,
            "Test Detector",
            0.0
        )

        # Define the expected classification labels.
        expected = ["spoof", "bonafide", "bonafide"]

        # Generate the predicted classification labels.
        actual = evaluation.predict_labels()

        # Verify that the boundary values are classified correctly.
        self.assertEqual(actual.tolist(), expected)

    def test_zero_error_rates(self):
        """Verify error rates when all predictions are correct."""

        records = pd.DataFrame({
            "actual_label": ["bonafide", "spoof"],
            "score": [2.0, -2.0]
        })

        evaluation = DetectorEvaluation(
            records,
            "Test Detector",
            0.0
        )

        results = evaluation.calculate_error_rates()

        self.assertEqual(results["false_positive_rate"], 0.0)
        self.assertEqual(results["false_negative_rate"], 0.0)

    def test_maximum_error_rates(self):
        """Verify error rates when all predictions are incorrect."""

        records = pd.DataFrame({
            "actual_label": ["bonafide", "spoof"],
            "score": [-2.0, 2.0]
        })

        evaluation = DetectorEvaluation(
            records,
            "Test Detector",
            0.0
        )

        results = evaluation.calculate_error_rates()

        self.assertEqual(results["false_positive_rate"], 100.0)
        self.assertEqual(results["false_negative_rate"], 100.0)

    def test_analyze_thresholds(self):
        """Verify error rates across multiple thresholds."""

        thresholds = [0.0, 1.0]

        results = analyze_thresholds(
            self.records,
            "Test Detector",
            thresholds
        )

        self.assertEqual(len(results), 2)

        self.assertEqual(
            results["threshold"].tolist(),
            [0.0, 1.0]
        )

        self.assertEqual(
            results["false_positive_rate"].tolist(),
            [50.0, 50.0]
        )

        self.assertEqual(
            results["false_negative_rate"].tolist(),
            [50.0, 25.0]
        )

    def test_analyze_thresholds_missing_classification(self):
        """Verify that missing classifications raise ValueError."""

        # Select only spoofed recordings.
        spoof_records = self.records[
            self.records["actual_label"] == "spoof"
            ]

        # Verify that the function raises the expected exception.
        with self.assertRaises(ValueError):
            analyze_thresholds(
                spoof_records,
                "Test Detector",
                [0.0]
            )
