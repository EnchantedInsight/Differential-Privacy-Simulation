Differential Privacy: Privacy-Utility Trade-off Analysis
Overview

This project investigates the relationship between privacy protection and statistical data utility using Differential Privacy (DP).

The implementation applies the Laplace Mechanism to synthetic income data to evaluate how different privacy parameters (ε) and dataset sizes influence statistical accuracy and resistance against Membership Inference Attacks.

The project was developed as part of an academic research project and uses Python-based simulations to demonstrate the practical implications of Differential Privacy.

Research Objectives

The project addresses three main research questions:

RQ1 – Data Utility: How does Differential Privacy affect the accuracy of statistical mean estimation under different privacy parameters and dataset sizes?
RQ2 – Membership Inference Resistance: How does the privacy parameter ε influence the success rate of Membership Inference Attacks?
RQ3 – Privacy-Utility Trade-off: How do dataset size and privacy parameters jointly influence statistical utility and privacy protection?
Experimental Setup

The experiments use a synthetically generated income dataset with the following characteristics:

Parameter	Value
Data type	Synthetic income data
Distribution	Clipped normal distribution
Mean income	€3,500
Standard deviation	€900
Income range	€1,000–€6,000
Dataset sizes	100, 1,000, 10,000
Privacy parameters (ε)	0.1, 0.5, 1, 2, 5
Privacy mechanism	Laplace Mechanism
Adjacency definition	Add/Remove
Random seed	42
Programming language	Python 3.12
Implemented Experiments
1. Differential Privacy – Data Utility

The first experiment evaluates the impact of the Laplace Mechanism on statistical mean estimation.

The implementation:

Generates synthetic income datasets.
Calculates the original arithmetic mean.
Determines the global sensitivity of the mean.
Applies Laplace noise according to the selected ε value.
Performs 1,000 independent simulations per parameter combination.
Compares empirical results with theoretical Laplace distribution properties.

Evaluation metrics:

Mean Absolute Error (MAE)
Mean Squared Error (MSE)
Standard Deviation (SD)
Bias
95% Bootstrap Confidence Intervals
Utility Quality Score (UQS)
2. Membership Inference Attack

The second experiment simulates a Membership Inference Attack against differentially private statistical mean releases.

The simulated attacker attempts to determine whether a specific individual's income record is included in a dataset based on a published noisy mean.

The implementation:

Constructs neighbouring datasets representing membership and non-membership.
Applies the Laplace Mechanism under both hypotheses.
Uses the optimal midpoint decision threshold.
Performs 1,000 simulation trials per parameter combination.
Compares empirical attack accuracy with random guessing and the theoretical Differential Privacy bound.

Evaluation metrics:

Membership Inference Attack Accuracy
Accuracy under H₀ and H₁
95% Wilson Confidence Intervals
Paired Bootstrap Confidence Intervals
Theoretical Privacy Bound
3. Combined Privacy-Utility Evaluation

A supplementary analysis combines the results of both experiments to examine the relationship between statistical accuracy and membership inference performance.

The evaluation includes:

MAE vs. Membership Inference Accuracy
MSE vs. Membership Inference Accuracy
Attack Advantage above random guessing
Comparison across dataset sizes and privacy parameters
Project Structure
text
Differential-Privacy/
│
├── utility_simulation.py
├── membership_attack.py
├── privacy_utility_tradeoff.py
│
├── results/
│   ├── utility/
│   │   ├── utility_summary.csv
│   │   └── utility_results.csv
│   │
│   └── membership_inference/
│       ├── membership_summary.csv
│       └── membership_results.csv
│
├── plots/
│   ├── utility/
│   └── membership_inference/
│
└── README.md


Note: The directory structure represents the intended project organisation. Adapt it if your actual repository differs.

Installation
Requirements
Python 3.12
NumPy
Pandas
Matplotlib
Install Dependencies

Clone the repository:

bash
git clone <YOUR-REPOSITORY-URL>
cd Differential-Privacy


Install the required Python packages:

bash
pip install numpy pandas matplotlib

Usage

Run the individual experiments from the project directory.

1. Data Utility Simulation

bash
python utility_simulation.py


2. Membership Inference Simulation

bash
python membership_attack.py


3. Combined Privacy-Utility Evaluation

bash
python privacy_utility_tradeoff.py


The scripts generate CSV files containing the experimental results and graphical representations of the evaluated metrics.

Key Findings

The experimental results demonstrate several important relationships:

Increasing ε reduces the amount of Laplace noise and improves statistical accuracy.
Larger datasets achieve substantially lower estimation errors under equivalent privacy settings.
Stronger privacy settings result in Membership Inference Attack accuracy closer to random guessing.
Increasing ε improves statistical utility but also increases the success rate of membership inference.
Larger datasets can achieve high statistical utility without requiring weaker privacy guarantees.

Within the investigated experimental environment, ε = 0.5 represents a reasonable compromise between statistical utility and privacy protection, particularly for datasets containing at least 1,000 records.

Limitations

This project is based on a controlled simulation environment and has several limitations:

Only synthetic income data is used.
The investigation focuses exclusively on the Laplace Mechanism.
Only arithmetic mean estimation is evaluated.
The Membership Inference Attack represents one specific attacker scenario.
Repeated statistical releases and cumulative privacy loss are not investigated.

The results should therefore not be interpreted as a comprehensive evaluation of Differential Privacy in real-world applications.

Technologies Used
Python 3.12 – Implementation and simulation
NumPy – Numerical calculations and random noise generation
Pandas – Data processing and CSV export
Matplotlib – Data visualisation
Academic Context

This project was developed as part of an academic research project investigating Differential Privacy and the trade-off between privacy protection and statistical data utility.

The theoretical foundations are based on established research on Differential Privacy, the Laplace Mechanism and Membership Inference Attacks.

License

This project is intended for educational and research purposes.
