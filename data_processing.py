import math

import pandas as pd


def load_metadata(file_path):
    """Load and validate metadata records from a text file.

    Args:
        file_path (str): Path to the metadata file.

    Returns:
        tuple: A pandas DataFrame containing valid metadata
            records and an integer count of invalid records.

    Raises:
        FileNotFoundError: If the metadata file does not exist.
    """

    # Create an empty list to store the metadata records.
    metadata_records = []

    # Initialize a counter to track invalid metadata records.
    invalid_records = 0

    # Use a context manager to open the metadata file in read
    # mode and automatically close it when finished.
    with open(file_path, "r", encoding="utf-8") as file:

        # Iterate through the metadata file while tracking line numbers.
        for line_number, line in enumerate(file, start=1):

            # Separate the string into individual fields.
            fields = line.split()

            # Count the number of fields in the metadata record.
            field_count = len(fields)

            # Validate the metadata record.
            try:
                if field_count != 13:
                    raise ValueError(
                        f"Expected 13 fields, found {field_count}"
                    )

                # Identify each recording.
                recording_id = fields[1]

                # Identify the audio compression condition.
                codec = fields[2]

                # Identify whether the recording is authentic or spoofed.
                actual_label = fields[5]

                # Identify the data subset for later filtering.
                subset = fields[7]

                # Validate the actual label.
                if actual_label not in ("bonafide", "spoof"):
                    raise ValueError(f"Invalid label: {actual_label}")

            except ValueError as error:

                # Increment the invalid record counter.
                invalid_records += 1

                # Display the line number and associated error message.
                print(f"Line {line_number}: {error}")

                # Skip the invalid record and continue to the next line.
                continue

            # Organize the extracted metadata fields into a dictionary.
            record = {
                "recording_id": recording_id,
                "codec": codec,
                "actual_label": actual_label,
                "subset": subset
            }

            # Add the metadata dictionary to the list of records.
            metadata_records.append(record)

    # Convert the list of metadata dictionaries into a pandas DataFrame.
    # Define the columns to preserve the structure even
    # if no valid metadata records are collected.
    metadata_df = pd.DataFrame(
        metadata_records,
        columns=["recording_id", "codec", "actual_label", "subset"]
    )

    # Return the DataFrame and invalid record count.
    return metadata_df, invalid_records



def load_scores(file_path):
    """Load and validate detector scores from a text file.

    Args:
        file_path (str): Path to the detector score file.

    Returns:
        tuple: A pandas DataFrame containing valid detector
            scores and an integer count of invalid records.

    Raises:
        FileNotFoundError: If the score file does not exist.
    """

    # Create an empty list to store the detector score records.
    score_records = []

    # Initialize a counter to track invalid score records.
    invalid_records = 0

    # Open the detector score file using a context manager.
    with open(file_path, "r", encoding="utf-8") as file:

        # Iterate through the file while tracking line numbers.
        for line_number, line in enumerate(file, start=1):

            # Separate the string into individual fields.
            fields = line.split()

            # Count the number of fields in the score record.
            field_count = len(fields)

            # Validate the detector score record.
            try:
                if field_count != 2:
                    raise ValueError(
                        f"Expected 2 fields, found {field_count}"
                    )

                # Identify the recording.
                recording_id = fields[0]

                # Convert the detector score from a string to a float.
                score = float(fields[1])

                # Verify that the score is a finite numerical value.
                if not math.isfinite(score):
                    raise ValueError(f"Invalid detector score: {score}")

            except ValueError as error:

                # Increment the invalid record counter.
                invalid_records += 1

                # Display the line number and associated error message.
                print(f"Line {line_number}: {error}")

                # Skip the invalid record.
                continue

            # Organize the extracted fields into a dictionary.
            record = {
                "recording_id": recording_id,
                "score": score
            }

            # Add the dictionary to the list of score records.
            score_records.append(record)

    # Convert the list of dictionaries into a pandas DataFrame.
    # Preserve the column structure even if the file is empty.
    scores_df = pd.DataFrame(
        score_records,
        columns=["recording_id", "score"]
    )

    # Return the DataFrame and invalid record count.
    return scores_df, invalid_records


def prepare_records(metadata_df, scores_df):
    """Prepare a combined DataFrame for detector performance analysis.
    Filter metadata to retain only evaluation records and merge them
    with their corresponding detector scores using recording IDs.

    Args:
    metadata_df (pd.DataFrame): A pandas DataFrame containing
        valid metadata records.
    scores_df (pd.DataFrame): A pandas DataFrame containing
        valid detector scores.

    Returns:
       tuple: A merged DataFrame and an integer count of unmatched evaluation records.

    Raises:
         ValueError: If duplicate recording IDs are detected or no matching
         evaluation records remain.
        """

    # Select only records belonging to the evaluation subset.
    eval_metadata = metadata_df[metadata_df["subset"] == "eval"]

    # Check for duplicate recording IDs in the evaluation metadata.
    if eval_metadata["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording IDs detected in metadata")

    # Check for duplicate recording IDs in the detector scores.
    if scores_df["recording_id"].duplicated().any():
        raise ValueError("Duplicate recording IDs detected in detector scores")

    # Merge evaluation metadata and scores using the recording ID.
    merged_df = pd.merge(
        eval_metadata,
        scores_df,
        on="recording_id",
        how="inner"
    )

    # Count evaluation records without matching detector scores.
    unmatched_records = len(eval_metadata) - len(merged_df)

    # Verify that matching evaluation records were collected.
    if merged_df.empty:
        raise ValueError("No matching evaluation records found")

    # Return the merged DataFrame and unmatched record count.
    return merged_df, unmatched_records