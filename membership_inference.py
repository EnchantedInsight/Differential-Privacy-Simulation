
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. EXPERIMENTAL PARAMETERS
# ==========================================

MEAN_INCOME = 3500
STD_INCOME = 900

LOWER_BOUND = 1000
UPPER_BOUND = 6000

DATASET_SIZES = [100, 1000, 10000]
EPSILON_VALUES = [0.1, 0.5, 1, 2, 5]

SIMULATIONS = 1000

RANDOM_SEED = 42


# ==========================================
# 2. OUTPUT DIRECTORIES
# ==========================================

RESULTS_DIR = Path("results/membership_inference")
PLOTS_DIR = Path("plots/membership_inference")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. DATA GENERATION
# ==========================================

def generate_income_data(n, rng):
    """
    Generates synthetic income data and clips
    all values to the predefined income range.
    """

    incomes = rng.normal(
        loc=MEAN_INCOME,
        scale=STD_INCOME,
        size=n
    )

    incomes = np.clip(
        incomes,
        LOWER_BOUND,
        UPPER_BOUND
    )

    return incomes


# ==========================================
# 4. CALCULATE SENSITIVITY
# ==========================================

def calculate_sensitivity(n):
    """
    Calculates the Add/Remove sensitivity bound.

    n represents the larger dataset size
    in a neighbouring dataset pair.
    """

    return (UPPER_BOUND - LOWER_BOUND) / n


# ==========================================
# 5. LAPALCE MECHANISM
# ==========================================

def laplace_mechanism(true_mean, sensitivity, epsilon, rng):
    """
    Applies the Laplace Mechanism to a statistical mean.
    """

    scale = sensitivity / epsilon

    noise = rng.laplace(
        loc=0,
        scale=scale
    )

    return true_mean + noise


# ==========================================
# 6. THEORETICAL PRIVACY BOUND
# ==========================================

def calculate_privacy_bound(epsilon):
    """
    Calculates the theoretical maximum
    membership inference accuracy implied
    by pure epsilon-Differential Privacy.
    """

    return np.exp(epsilon) / (1 + np.exp(epsilon))


# ==========================================
# 7. MEMBERSHIP INFERENCE ATTACK
# ==========================================

def membership_inference_attack(
    data_rng,
    noise_rng,
    n,
    epsilon
):
    """
    Simulates one Membership Inference Attack trial.

    H0: Target individual is absent.
    H1: Target individual is present.

    The attacker knows the remaining dataset
    and the possible income of the target individual.
    """

    # Generate the remaining dataset
    remaining_data = generate_income_data(n - 1, data_rng)

    # Generate the target individual's income
    target_income = generate_income_data(1, data_rng)[0]

    # Dataset under H0: target is absent
    mean_h0 = np.mean(remaining_data)

    # Dataset under H1: target is present
    dataset_h1 = np.append(remaining_data, target_income)

    mean_h1 = np.mean(dataset_h1)

    # Calculate sensitivity for the neighbouring pair
    sensitivity = calculate_sensitivity(n)

    # Calculate the same noise scale under both hypotheses
    scale = sensitivity / epsilon

    # Randomly select the true hypothesis
    # Equal prior probabilities: 50% / 50%
    true_hypothesis = data_rng.integers(0, 2)

    if true_hypothesis == 0:

        observed_output = laplace_mechanism(
            mean_h0,
            sensitivity,
            epsilon,
            noise_rng
        )

    else:

        observed_output = laplace_mechanism(
            mean_h1,
            sensitivity,
            epsilon,
            noise_rng
        )

    # Calculate optimal decision threshold
    threshold = (mean_h0 + mean_h1) / 2

    # Classification decision
    if mean_h1 > mean_h0:

        predicted_hypothesis = (
            1 if observed_output > threshold else 0
        )

    else:

        predicted_hypothesis = (
            1 if observed_output < threshold else 0
        )

    # Check whether the attack was successful
    correct = (
        predicted_hypothesis == true_hypothesis
    )

    return {
        "True Hypothesis": true_hypothesis,
        "Predicted Hypothesis": predicted_hypothesis,
        "Observed Output": observed_output,
        "Mean H0": mean_h0,
        "Mean H1": mean_h1,
        "Threshold": threshold,
        "Correct": int(correct)
    }


# ==========================================
# 8. WILSON CONFIDENCE INTERVAL
# ==========================================

def wilson_confidence_interval(successes, trials):
    """
    Calculates a 95% Wilson confidence interval
    for the observed attack accuracy.
    """

    z = 1.96

    p = successes / trials

    denominator = 1 + z**2 / trials

    centre = (
        p + z**2 / (2 * trials)
    ) / denominator

    margin = (
        z * np.sqrt(
            (p * (1 - p) / trials)
            + z**2 / (4 * trials**2)
        )
    ) / denominator

    lower = centre - margin
    upper = centre + margin

    return lower, upper


# ==========================================
# 9. RUN ATTACK SIMULATIONS
# ==========================================

def run_attack_simulation(
    n,
    epsilon,
    data_rng,
    noise_rng
):
    """
    Runs 1000 independent Membership Inference
    Attack trials for one parameter combination.
    """

    attack_results = []

    for _ in range(SIMULATIONS):

        result = membership_inference_attack(
            data_rng,
            noise_rng,
            n,
            epsilon
        )

        attack_results.append(result)

    attack_df = pd.DataFrame(attack_results)

    # Calculate attack accuracy
    successes = attack_df["Correct"].sum()

    accuracy = successes / SIMULATIONS

    # Calculate Wilson confidence interval
    ci_lower, ci_upper = wilson_confidence_interval(
        successes,
        SIMULATIONS
    )

    # Calculate theoretical privacy bound
    theoretical_bound = calculate_privacy_bound(epsilon)

    # Calculate sensitivity and noise scale
    sensitivity = calculate_sensitivity(n)
    noise_scale = sensitivity / epsilon

    # Aggregate results
    summary_result = {

        "Dataset Size": n,
        "Epsilon": epsilon,

        "Sensitivity": sensitivity,
        "Noise Scale": noise_scale,

        "Attack Accuracy": accuracy,
        "Theoretical Privacy Bound": theoretical_bound,

        "Accuracy CI Lower": ci_lower,
        "Accuracy CI Upper": ci_upper,

        "Successful Attacks": successes,
        "Total Simulations": SIMULATIONS
    }

    return summary_result, attack_df


# ==========================================
# 10. CREATE PLOTS
# ==========================================

def create_attack_plots(results_df):
    """
    Creates plots comparing empirical attack
    accuracy with the theoretical privacy bound.
    """

    plt.figure(figsize=(10, 6))

    for n in DATASET_SIZES:

        subset = results_df[
            results_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        plt.plot(
            subset["Epsilon"],
            subset["Attack Accuracy"],
            marker="o",
            label=f"Empirical n={n}"
        )

        plt.fill_between(
            subset["Epsilon"],
            subset["Accuracy CI Lower"],
            subset["Accuracy CI Upper"],
            alpha=0.15
        )

    # Theoretical privacy bound
    theoretical_values = [
        calculate_privacy_bound(e)
        for e in EPSILON_VALUES
    ]

    plt.plot(
        EPSILON_VALUES,
        theoretical_values,
        linestyle="--",
        marker="x",
        color="black",
        label="Theoretical Privacy Bound"
    )

    # Random guessing reference
    plt.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        label="Random Guessing (50%)"
    )

    plt.title("Membership Inference Attack Accuracy")
    plt.xlabel("Privacy Parameter (Epsilon)")
    plt.ylabel("Attack Accuracy")

    plt.xticks(EPSILON_VALUES)
    plt.ylim(0.45, 1.0)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "membership_inference_accuracy.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 11. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 60)
    print(" DIFFERENTIAL PRIVACY - MEMBERSHIP INFERENCE")
    print("=" * 60)

    # Separate random number generators
    seed_sequence = np.random.SeedSequence(RANDOM_SEED)

    data_seed, noise_seed = seed_sequence.spawn(2)

    data_rng = np.random.default_rng(data_seed)
    noise_rng = np.random.default_rng(noise_seed)

    summary_results = []
    all_attack_results = []

    # Run all parameter combinations
    for n in DATASET_SIZES:

        print(f"\nDataset Size: {n}")

        for epsilon in EPSILON_VALUES:

            print(f"Running epsilon = {epsilon} ...")

            summary, details = run_attack_simulation(
                n,
                epsilon,
                data_rng,
                noise_rng
            )

            summary_results.append(summary)

            details["Dataset Size"] = n
            details["Epsilon"] = epsilon

            all_attack_results.append(details)

    # Convert results into DataFrames
    summary_df = pd.DataFrame(summary_results)

    details_df = pd.concat(
        all_attack_results,
        ignore_index=True
    )

    # Display summary
    print("\nMEMBERSHIP INFERENCE RESULTS")
    print("=" * 60)

    print(summary_df.round(4).to_string(index=False))

    # Save summary results
    summary_df.to_csv(
        RESULTS_DIR / "membership_summary.csv",
        index=False
    )

    # Save individual attack results
    details_df.to_csv(
        RESULTS_DIR / "membership_results.csv",
        index=False
    )

    # Generate plots
    create_attack_plots(summary_df)

    print("\nSimulation completed successfully.")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
