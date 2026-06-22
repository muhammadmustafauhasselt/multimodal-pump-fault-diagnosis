# Multimodal Fault Diagnosis for Industrial IoT Systems using Large Language Models and Time-Series Reasoning

This repository contains the code, scripts, figures, and supporting files for the master's thesis:

**Multimodal Fault Diagnosis for Industrial IoT Systems using Large Language Models and Time-Series Reasoning**
Muhammad Mustafa
Master of Statistics and Data Science, Hasselt University
Academic Year 2025--2026

## Overview

This project investigates the use of foundation models for industrial fault diagnosis using multivariate sensor data from a centrifugal pump monitoring scenario. The study evaluates whether specialized time-series reasoning models, general-purpose Large Language Models, and multimodal vision-language models can identify common pump faults from sensor measurements.

The work focuses on five operating conditions:

* Normal operation
* Bearing wear
* Cavitation
* Overheating
* Blockage

Each generated sample contains six sensor variables:

* Temperature
* Vibration
* Pressure
* Flow rate
* Current
* Rotational speed

## Research Objective

The main objective is to compare different foundation-model approaches for industrial fault diagnosis using controlled synthetic Industrial Internet of Things sensor data.

The evaluated approaches include:

* ChatTS for time-series reasoning
* OpenAI GPT for numerical time-series reasoning
* Google Gemini for numerical time-series reasoning
* Llama 3.3 70B for numerical time-series reasoning
* A multimodal vision-language model using graphical sensor representations

## Dataset

A synthetic centrifugal pump dataset was generated using rule-based fault signatures derived from industrial maintenance literature. The generated data represent five operating conditions and six sensor variables.

The final evaluation dataset used in the thesis contained:

* 50 balanced samples
* 10 samples per operating condition
* 256 time steps per sensor
* 6 sensor variables per sample

Large generated data files are not included in the repository because they exceed GitHub's file-size limit. The data generation scripts can be used to regenerate the synthetic datasets locally.

## Main Results

The main numerical-input results reported in the thesis were:

| Model         | Accuracy |
| ------------- | -------: |
| ChatTS        |      76% |
| Llama 3.3 70B |      62% |
| OpenAI GPT    |      48% |
| Gemini        |      22% |

The image-based multimodal approach achieved 100% accuracy on the controlled synthetic evaluation dataset. This result should be interpreted carefully as evidence of strong visual separability in the generated synthetic data, not as proof of perfect real-world fault diagnosis.

## Important Limitations

The results should be interpreted as an initial controlled study rather than deployment-ready evidence.

Important limitations include:

* The dataset is synthetic and does not fully represent real industrial complexity.
* The final evaluation used a limited balanced test set of 50 samples.
* Results may be sensitive to the selected synthetic examples.
* ChatTS was mainly evaluated as a classifier, although its native strength is descriptive time-series analysis.
* Domain-specific localization or adaptation of ChatTS was not performed.
* Real-world validation on industrial sensor datasets is required before deployment conclusions can be drawn.

## Repository Structure

The repository contains scripts and files for:

* Synthetic pump sensor data generation
* Fault-signature definition
* Dataset formatting
* Model evaluation
* Result parsing
* Metric calculation
* Figure and confusion-matrix generation
* Thesis-related supporting files

A typical structure is:

```text
.
├── TS-SYNTHETIC-PIPELINE/
│   ├── utils/
│   ├── config/
│   ├── scripts/
│   └── figures/
├── results/
├── figures/
├── README.md
└── thesis files
```

The exact folder structure may vary depending on the local version of the project.

## Environment

The project was implemented mainly in Python. The main libraries used include:

* NumPy
* Pandas
* Matplotlib
* scikit-learn
* tqdm
* model-specific API clients where required

To install dependencies, use the available requirements file if present:

```bash
pip install -r requirements.txt
```

If no requirements file is available, install the core packages manually:

```bash
pip install numpy pandas matplotlib scikit-learn tqdm
```

API-based experiments require valid API access for the corresponding model providers. API keys and private configuration files should not be committed to this repository.

## Reproducibility Notes

To reproduce the workflow:

1. Generate synthetic pump sensor data using the data-generation scripts.
2. Create or select a balanced evaluation dataset.
3. Format the samples for each model input type.
4. Run the model-evaluation scripts.
5. Parse predictions and compute evaluation metrics.
6. Generate plots and confusion matrices.

Large generated datasets are excluded from version control. Regenerate them locally when needed.

## Security and File Policy

The following files should not be pushed to GitHub:

* API keys
* `.env` files
* access tokens
* model checkpoints
* virtual environments
* large generated datasets
* files larger than GitHub's 100 MB limit

The `.gitignore` file should exclude generated data and private files.

## Thesis Context

This repository supports the thesis experiments and should be viewed as research code for a controlled academic study. The results are based on synthetic fault scenarios and should not be interpreted as a validated industrial deployment system.

## Author

Muhammad Mustafa
Master of Statistics and Data Science
Hasselt University
Email: [muhammad.mustafa@student.uhasselt.be](mailto:muhammad.mustafa@student.uhasselt.be)

## Repository

https://github.com/muhammadmustafauhasselt/multimodal-pump-fault-diagnosis
