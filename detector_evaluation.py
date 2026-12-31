import pandas as pd


class DetectorEvaluation:
    """Evaluate the performance of a synthetic speech detector.

    Attributes:
        records (pd.DataFrame): Combined evaluation metadata
            and detector scores.
        model_name (str): Name of the detector being evaluated.
        threshold (float): Numerical cutoff used to classify
            recordings as authentic or spoofed.
    """

    def __init__(self, records, model_name, threshold):
        """Initialize a detector evaluation object.

        Args:
            records (pd.DataFrame): Combined evaluation records.
            model_name (str): Name of the detector.
            threshold (float): Classification threshold.
        """

        # Store the combined research DataFrame.
        self.records = records

        # Store the name of the detector being evaluated.
        self.model_name = model_name

        # Store the classification threshold.
        self.threshold = threshold

    def predict_labels(self):
        """Predict recording labels using the classification threshold.

        Returns:
            pd.Series: Predicted labels for each recording, classified as
                bonafide or spoof.
        """

        # Create a Series containing the default predicted label.
        predicted_labels = pd.Series(
            "bonafide",
            index=self.records.index
        )

        # Identify recordings with scores below the threshold.
        spoof_mask = self.records["score"] < self.threshold

        # Assign the spoof label to recordings below the threshold.
        predicted_labels[spoof_mask] = "spoof"

        # Return the predicted classification labels.
        return predicted_labels

    def calculate_error_rates(self):
        """Calculate false-positive and false-negative rates.

        Returns:
            dict: False-positive and false-negative rates
                expressed as percentages.

        Raises:
            ValueError: If either actual classification is absent.
        """

        # Retrieve the actual classification labels.
        actual_labels = self.records["actual_label"]

        # Generate predicted labels using the current threshold.
        predicted_labels = self.predict_labels()

        # Count the total number of authentic recordings.
        total_bonafide = (actual_labels == "bonafide").sum()

        # Count the total number of spoofed recordings.
        total_spoof = (actual_labels == "spoof").sum()

        # Prevent division by zero.
        if total_bonafide == 0 or total_spoof == 0:
            raise ValueError("Both actual classifications are required")

        # Count authentic recordings incorrectly classified as spoof.
        false_positives = (
                (actual_labels == "bonafide")
                & (predicted_labels == "spoof")
        ).sum()

        # Count spoofed recordings incorrectly classified as authentic.
        false_negatives = (
                (actual_labels == "spoof")
                & (predicted_labels == "bonafide")
        ).sum()

        # Calculate the false-positive rate as a percentage.
        false_positive_rate = (
                                      false_positives / total_bonafide
                              ) * 100

        # Calculate the false-negative rate as a percentage.
        false_negative_rate = (
                                      false_negatives / total_spoof
                              ) * 100

        # Return both error rates in a dictionary.
        return {
            "false_positive_rate": false_positive_rate,
            "false_negative_rate": false_negative_rate
        }

    def compare_codecs(self):
        """Compare false-negative rates across audio codecs.

        Returns:
            pd.DataFrame: A DataFrame containing each codec,
                total spoofed recordings, missed detections,
                and false-negative rates as percentages.

        Raises:
            ValueError: If no spoofed recordings are available.
        """

        # Generate predicted classification labels.
        predicted_labels = self.predict_labels()

        # Create a copy of the research DataFrame.
        analysis_df = self.records.copy()

        # Add the predicted labels to the copied DataFrame.
        analysis_df["predicted_label"] = predicted_labels

        # Select only actual spoofed recordings.
        spoof_records = analysis_df[
            analysis_df["actual_label"] == "spoof"
            ]

        # Verify that spoofed recordings are available.
        if spoof_records.empty:
            raise ValueError("No spoofed recordings available")

        # Create a list to store the codec comparison results.
        codec_results = []

        # Group spoofed recordings by their audio codec.
        for codec, group in spoof_records.groupby("codec"):
            # Count the total spoofed recordings for this codec.
            total_spoof = len(group)

            # Count spoofed recordings incorrectly classified as authentic.
            missed_spoof = (
                    group["predicted_label"] == "bonafide"
            ).sum()

            # Calculate the false-negative rate as a percentage.
            false_negative_rate = (
                                          missed_spoof / total_spoof
                                  ) * 100

            # Organize the results for this codec into a dictionary.
            result = {
                "codec": codec,
                "total_spoof": total_spoof,
                "missed_spoof": missed_spoof,
                "false_negative_rate": false_negative_rate
            }

            # Add the dictionary to the list of codec results.
            codec_results.append(result)

        # Convert the codec results into a pandas DataFrame.
        return pd.DataFrame(codec_results)


def analyze_thresholds(records, model_name, thresholds):
    """Evaluate detector performance across classification thresholds.

    Args:
        records (pd.DataFrame): Combined evaluation records.
        model_name (str): Name of the speech detection model.
        thresholds (list or np.ndarray): Classification thresholds to evaluate.

    Returns:
        pd.DataFrame: Error rates for each classification threshold.

    Raises:
        ValueError: If either actual classification is missing.
    """

    # Create a list to store the threshold analysis results.
    threshold_results = []

    # Evaluate detector performance at each threshold.
    for threshold in thresholds:
        # Create an evaluation object for the current threshold.
        threshold_evaluation = DetectorEvaluation(
            records,
            model_name,
            threshold
        )

        # Calculate error rates at the current threshold.
        rates = threshold_evaluation.calculate_error_rates()

        # Organize the threshold and error rates into a dictionary.
        result = {
            "threshold": threshold,
            "false_positive_rate": rates["false_positive_rate"],
            "false_negative_rate": rates["false_negative_rate"]
        }

        # Add the dictionary to the list of threshold results.
        threshold_results.append(result)

    # Convert the threshold results into a pandas DataFrame.
    threshold_df = pd.DataFrame(threshold_results)

    # Return the threshold analysis results.
    return threshold_df
