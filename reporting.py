import matplotlib.pyplot as plt


def plot_threshold_rates(results, file_path):
    """Create a line graph of detector error rates across thresholds.

    Args:
        results (pd.DataFrame): Threshold analysis results containing
            false-positive and false-negative rates.
        file_path (str): Path where the graph will be saved.

    Raises:
        OSError: If the graph cannot be saved.
    """

    # Create a figure and axes for the line graph.
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot false-positive rates across classification thresholds.
    ax.plot(
        results["threshold"],
        results["false_positive_rate"],
        label="False-positive Rate"
    )

    # Plot false-negative rates across classification thresholds.
    ax.plot(
        results["threshold"],
        results["false_negative_rate"],
        label="False-negative Rate"
    )

    # Add a descriptive title and axis labels.
    ax.set_title("Detector Error Rates Across Classification Thresholds")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Error Rate (%)")

    # Set the vertical axis to display percentages from 0 to 100.
    ax.set_ylim(0, 100)

    # Display a legend identifying the two lines.
    ax.legend()

    # Add gridlines to improve readability.
    ax.grid(True)

    # Adjust the layout to prevent overlapping elements.
    fig.tight_layout()

    # Save the graph using a context manager.
    with open(file_path, "wb") as file:
        fig.savefig(file, format="png", dpi=300)

    # Close the figure to release resources.
    plt.close(fig)


def plot_codec_errors(results, file_path):
    """Create a bar graph of false-negative rates by audio codec.

    Args:
        results (pd.DataFrame): Audio codec comparison results
            containing false-negative rates.
        file_path(str): Path where the graph will be saved.

     Raises:
        OSError: If the graph cannot be saved.
    """

    # Create a figure and axes for the bar graph.
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot false-negative rates for each audio codec.
    ax.bar(
        results["codec"],
        results["false_negative_rate"]
    )

    # Add a descriptive title and axis labels.
    ax.set_title("False-Negative Rates by Audio Codec")
    ax.set_xlabel("Audio Codec")
    ax.set_ylabel("False Negative Rate (%)")

    # Set the vertical axis to display percentages from 0 to 100.
    ax.set_ylim(0, 100)

    # Rotate the codec labels to improve readability.
    ax.tick_params(axis='x', labelrotation=45)

    # Adjust the layout to prevent overlapping elements.
    fig.tight_layout()

    # Save the graph using a context manager.
    with open(file_path, "wb") as file:
        fig.savefig(file, format="png", dpi=300)

    # Close the figure to release resources.
    plt.close(fig)


def write_report(results, file_path):
    """Write a summary of the detector evaluation results.

    Args:
        results (dict): Dictionary containing the research results.
        file_path (str): Path where the report will be saved.

    Raises:
        OSError: If the report cannot be written.
    """

    # Open the report file in write mode.
    with open(file_path, "w", encoding="utf-8") as file:
        # Write the research project title.
        file.write(
            "Evaluating Synthetic Speech Detection "
            "for Financial Fraud Prevention\n"
        )

        # Write the detector information.
        file.write("\nDetector Information\n")
        file.write(f"Model: {results['model_name']}\n")
        file.write(f"Threshold: {results['threshold']}\n")

        # Write the data preparation results.
        file.write("\nData Preparation Results\n")
        file.write(
            f"Metadata records: {results['metadata_count']}\n"
        )
        file.write(
            f"Detector score records: {results['score_count']}\n"
        )
        file.write(
            f"Evaluation records: {results['evaluation_count']}\n"
        )
        file.write(
            f"Invalid metadata records: {results['invalid_metadata']}\n"
        )
        file.write(
            f"Invalid score records: {results['invalid_scores']}\n"
        )
        file.write(
            f"Unmatched records: {results['unmatched_records']}\n"
        )

        # Write the overall detector performance results.
        file.write("\nDetector Performance Results\n")
        file.write(
            f"False-positive rate: "
            f"{results['false_positive_rate']:.2f}%\n"
        )
        file.write(
            f"False-negative rate: "
            f"{results['false_negative_rate']:.2f}%\n"
        )

        # Write the classification threshold analysis information.
        file.write("\nClassification Threshold Analysis\n")
        file.write(
            f"Thresholds evaluated: {results['threshold_count']}\n"
        )
        file.write(
            f"Minimum threshold: {results['minimum_score']:.6f}\n"
        )
        file.write(
            f"Maximum threshold: {results['maximum_score']:.6f}\n"
        )

        # Write the audio codec comparison results.
        file.write("\nAudio Codec Comparison\n")
        file.write(
            results["codec_results"].to_string(index=False)
        )
        file.write("\n")
