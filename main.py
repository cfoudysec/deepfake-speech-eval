import numpy as np

from data_processing import load_metadata, load_scores, prepare_records
from detector_evaluation import DetectorEvaluation, analyze_thresholds
from reporting import plot_threshold_rates, plot_codec_errors, write_report


def main():
    """Run the synthetic speech detection evaluation application.

     Raises:
        OSError: If an input or output file cannot be accessed.
        ValueError: If the evaluation data is invalid.
    """

    # Store the relative path to the original research files.
    metadata_path = "data/trial_metadata.txt"
    scores_path = "data/score.txt"

    # Load the metadata and unpack the returned values.
    metadata_df, invalid_metadata = load_metadata(metadata_path)

    # Display the total number of invalid metadata records.
    print(f"Invalid metadata records: {invalid_metadata}")

    # Load the detector scores and unpack the returned values.
    scores_df, invalid_scores = load_scores(scores_path)

    # Display a heading for the detector score results.
    print("\nDetector score results:")

    # Display the total number of invalid score records.
    print(f"Invalid score records: {invalid_scores}")

    # Prepare the combined DataFrame for detector performance analysis.
    merged_df, unmatched_records = prepare_records(
        metadata_df, scores_df
    )

    # Display a heading for the combined research data.
    print("\nCombined research data:")

    # Display the number of evaluation records without matching scores.
    print(f"Unmatched evaluation records: {unmatched_records}")

    # Create a detector evaluation object with an initial threshold.
    evaluation = DetectorEvaluation(
        merged_df,
        "LFCC-GMM",
        0.0
    )

    # Calculate the detector's false-positive and false-negative rates.
    error_rates = evaluation.calculate_error_rates()

    # Display the detector evaluation results.
    print("\nDetector performance results:")
    print(f"Model: {evaluation.model_name}")
    print(f"Threshold: {evaluation.threshold}")

    # Display the false-positive and false-negative rates.
    print(
        f"False-positive rate: "
        f"{error_rates['false_positive_rate']:.2f}%"
    )

    print(
        f"False-negative rate: "
        f"{error_rates['false_negative_rate']:.2f}%"
    )

    # Compare missed detection rates across audio codecs.
    codec_results = evaluation.compare_codecs()

    # Display the codec comparison results.
    print("\nAudio codec comparison:")
    print(codec_results)

    # Identify the minimum and maximum detector scores.
    minimum_score = merged_df["score"].min()
    maximum_score = merged_df["score"].max()

    # Generate 51 evenly spaced classification thresholds.
    thresholds = np.linspace(
        minimum_score,
        maximum_score,
        51
    )

    # Evaluate detector performance across classification thresholds.
    threshold_df = analyze_thresholds(
        merged_df,
        evaluation.model_name,
        thresholds
    )

    # Generate and save the threshold analysis line graph.
    plot_threshold_rates(
        threshold_df,
        "output/threshold_error_rates.png"
    )

    # Confirm that the graph has been saved.
    print("\nThreshold analysis graph saved.")

    # Generate and save audio codec comparison bar graph.
    plot_codec_errors(
        codec_results,
        "output/codec_error_rates.png"
    )

    # Confirm that the graph has been saved.
    print("\nAudio codec comparison graph saved.")

    # Organize the research results into a dictionary for reporting.
    report_results = {
        "model_name": evaluation.model_name,
        "threshold": evaluation.threshold,
        "metadata_count": len(metadata_df),
        "score_count": len(scores_df),
        "evaluation_count": len(merged_df),
        "invalid_metadata": invalid_metadata,
        "invalid_scores": invalid_scores,
        "unmatched_records": unmatched_records,
        "false_positive_rate": error_rates["false_positive_rate"],
        "false_negative_rate": error_rates["false_negative_rate"],
        "threshold_count": len(thresholds),
        "minimum_score": minimum_score,
        "maximum_score": maximum_score,
        "codec_results": codec_results
    }

    # Generate and save the written research summary.
    write_report(
        report_results,
        "output/summary_report.txt"
    )

    # Confirm that the report has been saved.
    print("\nResearch summary report saved.")


# Run the application only when this file is executed directly.
if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        print(f"File error: {error}")
    except ValueError as error:
        print(f"Data error: {error}")
