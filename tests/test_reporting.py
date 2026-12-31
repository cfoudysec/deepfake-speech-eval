import unittest

from reporting import write_report


class TestReporting(unittest.TestCase):
    """Test error handling in the research report generation function."""

    def test_write_report_invalid_path(self):
        """Verify that an invalid output path raises OSError."""

        # Verify that writing to a nonexistent directory fails.
        with self.assertRaises(OSError):
            write_report(
                {},
                "nonexistent_directory/summary_report.txt"
            )