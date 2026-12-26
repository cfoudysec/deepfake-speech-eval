# Evaluating Synthetic Speech Detection for Financial Fraud Prevention

**Author:** Charlotte Foudy

## Project Overview

This Python application evaluates the performance of a synthetic speech detection model using existing detector scores from the ASVspoof 2021 Deepfake dataset.

The project explores the potential limitations of synthetic speech detection in financial fraud prevention, particularly when fraudulent audio is incorrectly classified as authentic speech.

## Project Objectives

- Load, validate and combine metadata and detector scores.
- Calculate false-positive and false-negative rates.
- Evaluate detector performance across 51 classification thresholds.
- Compare false-negative rates across nine audio compression conditions.
- Generate visualizations and a written research summary.

## Dataset

This project uses metadata and precomputed detector scores from the ASVspoof 2021 Speech Deepfake (DF) evaluation package.

The detector evaluated in this project is the Linear Frequency Cepstral Coefficients–Gaussian Mixture Model (LFCC-GMM) baseline detector.

Two input files are required in the `data/` directory:

- `trial_metadata.txt`: Recording metadata and actual classifications.
- `score.txt`: Precomputed LFCC-GMM detector scores.

The full input files are not included in this repository. To reproduce the analysis:

1. Download and extract the official [DF evaluation package](https://www.asvspoof.org/asvspoof2021/DF-keys-full.tar.gz).
2. Locate `DF/CM/trial_metadata.txt` and `DF/CM/LFCC-GMM/score.txt` within the extracted package (these may be under a `keys/` directory).
3. Copy both files into this project's `data/` directory, keeping their original filenames.

The metadata file has 13 whitespace-separated fields per record; the score file has a recording ID and a numeric score per record. The application joins these files on recording ID and retains the `eval` subset.

Both files contain 611,829 records. After filtering and merging the data, the application analyzes 533,928 matched evaluation records.

### Data Sources

- Official ASVspoof website: https://www.asvspoof.org/
- Evaluation package documentation: https://github.com/asvspoof-challenge/2021/tree/main/eval-package
- Evaluation package: https://www.asvspoof.org/asvspoof2021/DF-keys-full.tar.gz

This project uses existing research data and detector scores. It does not train a new detection model or directly process audio recordings.

### Data Attribution and Licensing

The original research data and baseline detector scores are credited to the ASVspoof 2021 Challenge organizers. The official ASVspoof website identifies the 2021 speech databases as available under the Open Data Commons Attribution License. The separate evaluation metadata and baseline score archive is not redistributed here; obtain it from the official source and follow its applicable terms. Small test fixtures include sample records adapted from the ASVspoof evaluation data.

This application is intended for research and educational purposes.

- Official source: https://www.asvspoof.org/index2021.html
- Speech Deepfake Database: https://doi.org/10.5281/zenodo.4835108

## Requirements

- Python 3.10 or later
- pandas
- NumPy
- Matplotlib

## Installation

On macOS or Linux, from the main project directory, create a virtual environment and install the required libraries:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the Application

After obtaining the two input files as described above, from the main project directory execute:

```bash
python3 main.py
```

The application loads and validates the input files, evaluates detector performance, displays research results and saves two visualizations and a written summary in the `output` directory.

## Project Structure

- `main.py`: Coordinates application execution.
- `data_processing.py`: Loads, validates, filters and merges input data.
- `detector_evaluation.py`: Contains the DetectorEvaluation class and threshold analysis function.
- `reporting.py`: Generates visualizations and the written research report.
- `requirements.txt`: Lists required third-party libraries.
- `data/`: Location for the separately downloaded input files.
- `output/`: Contains generated research results.
- `tests/`: Contains unit tests and test fixtures.

## Running Unit Tests

From the main project directory, execute:

```bash
python3 -m unittest discover -s tests -v
```

The 24 unit tests evaluate normal inputs, edge cases and error conditions using small fixtures and in-memory data. They do not require the full research dataset.

## Research Findings

For this analysis, spoofed speech is the positive class: a false positive is genuine speech classified as spoofed, and a false negative is spoofed speech classified as genuine. At an illustrative classification threshold of 0.0, the detector produced the following results:

- False-positive rate: 10.64%
- False-negative rate: 54.52%
- Lowest false-negative rate by compression condition: 46.34% (mp3m4a)
- Highest false-negative rate by compression condition: 70.03% (low_ogg)

These findings demonstrate the importance of examining classification thresholds and audio compression conditions when evaluating synthetic speech detection performance.

### Threshold analysis

![False-positive and false-negative rates across thresholds](output/threshold_error_rates.png)

### Audio compression comparison

![False-negative rates across audio compression conditions](output/codec_error_rates.png)

[Full research summary](output/summary_report.txt)

## Project Limitations

This project evaluates existing detector scores rather than training a new machine learning model or directly processing audio recordings. The findings are limited to the selected dataset and detector and do not establish performance in real-world financial environments.

## Acknowledgments

The ASVspoof 2021 research challenge provided the dataset used in this project.

## License

The project software and associated original documentation are available under the [MIT License](LICENSE), to the extent the author holds the rights to license them. Third-party research data, including ASVspoof-derived fixture records, is excluded from this grant and remains subject to its original terms.
