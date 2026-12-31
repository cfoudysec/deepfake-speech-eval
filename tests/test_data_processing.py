
import unittest

import pandas as pd

from data_processing import load_metadata, load_scores, prepare_records


class TestDataProcessing(unittest.TestCase):
    """Test the application's data processing functions."""

    def test_load_metadata_malformed_records(self):
        """Verify that malformed metadata records are excluded."""

        # Load the sample metadata file.
        metadata_df, invalid_records = load_metadata(
            "tests/fixtures/sample_metadata.txt"
        )

        # Verify that three valid records were collected.
        self.assertEqual(len(metadata_df), 3)

        # Verify that two invalid records were rejected.
        self.assertEqual(invalid_records, 2)

        # Verify the dimensions of the DataFrame.
        self.assertEqual(metadata_df.shape, (3, 4))

    def test_load_metadata_empty_file(self):
        """Verify that an empty file preserves the DataFrame structure."""

        # Load the empty metadata file.
        metadata_df, invalid_records = load_metadata(
            "tests/fixtures/empty_metadata.txt"
        )

        # Verify that the DataFrame has no rows and four columns.
        self.assertEqual(metadata_df.shape, (0, 4))

        # Verify that the expected column names are preserved.
        self.assertEqual(
            list(metadata_df.columns),
            ["recording_id", "codec", "actual_label", "subset"]
        )

        # Verify that no invalid records were detected.
        self.assertEqual(invalid_records, 0)

    def test_load_metadata_missing_file(self):
        """Verify that a missing file raises FileNotFoundError."""

        # Attempt to load a file that does not exist.
        with self.assertRaises(FileNotFoundError):
            load_metadata("tests/fixtures/nonexistent.txt")

    def test_load_scores_malformed_records(self):
        """Verify that invalid detector scores are excluded."""

        # Load the sample detector score file.
        scores_df, invalid_records = load_scores(
            "tests/fixtures/sample_scores.txt"
        )

        # Verify that three valid records were collected.
        self.assertEqual(len(scores_df), 3)

        # Verify that four invalid records were rejected.
        self.assertEqual(invalid_records, 4)

        # Verify the dimensions of the DataFrame.
        self.assertEqual(scores_df.shape, (3, 2))

        # Verify that the correct numerical scores were retained.
        self.assertEqual(
            list(scores_df["score"]),
            [1.25, -0.75, 0.0]
        )

    def test_load_scores_empty_file(self):
        """Verify that an empty file preserves the DataFrame structure."""

        # Load the empty detector score file.
        scores_df, invalid_records = load_scores(
            "tests/fixtures/empty_scores.txt"
        )

        # Verify that the DataFrame has no rows and two columns.
        self.assertEqual(scores_df.shape, (0, 2))

        # Verify that the expected column names are preserved.
        self.assertEqual(
            list(scores_df.columns),
            ["recording_id", "score"]
        )

        # Verify that no invalid records were detected.
        self.assertEqual(invalid_records, 0)

    def test_load_scores_missing_file(self):
        """Verify that a missing file raises FileNotFoundError."""

        # Attempt to load a score file that does not exist.
        with self.assertRaises(FileNotFoundError):
            load_scores("tests/fixtures/nonexistent_scores.txt")

    def test_prepare_records_unmatched_records(self):
        """Verify that unmatched evaluation records are counted."""

        # Create metadata containing two evaluation records.
        metadata_df = pd.DataFrame({
            "recording_id": ["A", "B"],
            "codec": ["nocodec", "mp3m4a"],
            "actual_label": ["bonafide", "spoof"],
            "subset": ["eval", "eval"]
        })

        # Create a score for only one recording.
        scores_df = pd.DataFrame({
            "recording_id": ["A"],
            "score": [2.5],
        })

        # Prepare the combined DataFrame.
        merged_df, unmatched_records = prepare_records(
            metadata_df, scores_df
        )

        # Verify that only the matching record was retained.
        self.assertEqual(len(merged_df), 1)

        # Verify that one evaluation record was unmatched.
        self.assertEqual(unmatched_records, 1)

    def test_prepare_records_duplicate_metadata(self):
        """Verify that duplicate metadata IDs raise ValueError."""

        # Create metadata containing a duplicate recording ID.
        metadata_df = pd.DataFrame({
            "recording_id": ["A", "A"],
            "codec": ["nocodec", "nocodec"],
            "actual_label": ["bonafide", "bonafide"],
            "subset": ["eval", "eval"]
        })

        # Create a detector score DataFrame.
        scores_df = pd.DataFrame({
            "recording_id": ["A"],
            "score": [2.5],
        })

        # Verify that duplicate metadata IDs raise an exception.
        with self.assertRaises(ValueError):
            prepare_records(metadata_df, scores_df)

    def test_prepare_records_duplicate_scores(self):
        """Verify that duplicate score IDs raise ValueError."""

        # Create a valid metadata DataFrame.
        metadata_df = pd.DataFrame({
            "recording_id": ["A"],
            "codec": ["nocodec"],
            "actual_label": ["bonafide"],
            "subset": ["eval"]
        })

        # Create detector scores containing a duplicate ID.
        scores_df = pd.DataFrame({
            "recording_id": ["A", "A"],
            "score": [2.5, 3.0],
        })

        # Verify that duplicate score IDs raise an exception.
        with self.assertRaises(ValueError):
            prepare_records(metadata_df, scores_df)

    def test_prepare_records_no_matches(self):
        """Verify that no matching records raises ValueError."""

        # Create a metadata DataFrame.
        metadata_df = pd.DataFrame({
            "recording_id": ["A"],
            "codec": ["nocodec"],
            "actual_label": ["bonafide"],
            "subset": ["eval"]
        })

        # Create a detector score with a different recording ID.
        scores_df = pd.DataFrame({
            "recording_id": ["B"],
            "score": [-3.0],
        })

        # Verify that an empty merge raises an exception.
        with self.assertRaises(ValueError):
            prepare_records(metadata_df, scores_df)

    def test_prepare_records_successful_merge(self):
        """Verify that evaluation metadata and scores merge correctly."""

        # Create a small metadata DataFrame for testing.
        metadata_df = pd.DataFrame({
            "recording_id": ["A", "B", "C"],
            "codec": ["nocodec", "mp3m4a", "low_m4a"],
            "actual_label": ["bonafide", "spoof", "spoof"],
            "subset": ["eval", "eval", "progress"]
        })

        # Create a small detector scores DataFrame for testing.
        scores_df = pd.DataFrame({
            "recording_id": ["A", "B", "C"],
            "score": [2.5, -3.0, 1.0],
        })

        # Prepare the combined DataFrame.
        merged_df, unmatched_records = prepare_records(
            metadata_df, scores_df
        )

        # Verify that only two evaluation records were retained.
        self.assertEqual(merged_df.shape, (2, 5))

        # Verify that the correct recording IDs were retained.
        self.assertEqual(
            list(merged_df["recording_id"]),
            ["A", "B"]
        )

        # Verify that all retained records belong to eval.
        self.assertEqual(
            list(merged_df["subset"]),
            ["eval", "eval"]
        )

        # Verify that no evaluation records are unmatched.
        self.assertEqual(unmatched_records, 0)

# Run the unit tests when this file is executed directly.
if __name__ == "__main__":
    unittest.main()
