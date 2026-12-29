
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

SIMULATIONS_PER_HYPOTHESIS = 1000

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
    Generates synthetic income data using a normal
    distribution followed by clipping.

    This produces a clipped normal distribution,
    not a mathematically truncated normal distribution.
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
# 5. LAPLACE MECHANISM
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
    Calculates the theoretical maximum membership
    inference accuracy implied by pure epsilon-DP.

    Equal prior probabilities are assumed.
    """

    return 1 / (1 + np.exp(-epsilon))


# ==========================================
# 7. CLASSIFICATION DECISION
# ==========================================

def classify_output(observed_output, mean_h0, mean_h1):
    """
    Classifies an observed output using the optimal
    midpoint threshold for two Laplace distributions
    with identical noise scales.
    """

    threshold = (mean_h0 + mean_h1) / 2

    if mean_h1 > mean_h0:
        predicted_hypothesis = (
            1 if observed_output > threshold else 0
        )
    else:
        predicted_hypothesis = (
            1 if observed_output < threshold else 0
        )

    return predicted_hypothesis, threshold


# ==========================================
# 8. WILSON CONFIDENCE INTERVAL
# ==========================================

def wilson_confidence_interval(successes, trials):
    """
    Calculates a 95% Wilson confidence interval.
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
# 9. GENERATE ONE NEIGHBOURING DATASET PAIR
# ==========================================

def generate_neighbouring_datasets(n, data_rng):
    """
    Generates two neighbouring datasets.

    H0: Target individual is absent.
    H1: Target individual is present.

    The attacker knows the remaining dataset
    and the target individual's possible income.
    """

    remaining_data = generate_income_data(
        n - 1,
        data_rng
    )

    target_income = generate_income_data(
        1,
        data_rng
    )[0]

    mean_h0 = np.mean(remaining_data)

    dataset_h1 = np.append(
        remaining_data,
        target_income
    )

    mean_h1 = np.mean(dataset_h1)

    return mean_h0, mean_h1, target_income


# ==========================================
# 10. RUN ATTACK SIMULATIONS
# ==========================================

def run_attack_simulation(
    n,
    epsilon,
    data_rng,
    noise_h0_rng,
    noise_h1_rng
):
    """
    Runs exactly 1000 simulations under H0
    and another 1000 simulations under H1.

    Each trial uses a newly generated neighbouring
    dataset pair.

    Both hypotheses use the same sensitivity
    and Laplace noise scale.
    """

    sensitivity = calculate_sensitivity(n)

    noise_scale = sensitivity / epsilon

    attack_results = []

    for simulation in range(SIMULATIONS_PER_HYPOTHESIS):

        # Generate neighbouring datasets
        mean_h0, mean_h1, target_income = (
            generate_neighbouring_datasets(
                n,
                data_rng
            )
        )

        # ======================================
        # H0: Target individual is absent
        # ======================================

        observed_h0 = laplace_mechanism(
            mean_h0,
            sensitivity,
            epsilon,
            noise_h0_rng
        )

        predicted_h0, threshold = classify_output(
            observed_h0,
            mean_h0,
            mean_h1
        )

        correct_h0 = int(predicted_h0 == 0)

        attack_results.append({

            "Hypothesis": "H0",
            "True Hypothesis": 0,
            "Predicted Hypothesis": predicted_h0,
            "Observed Output": observed_h0,
            "Mean H0": mean_h0,
            "Mean H1": mean_h1,
            "Target Income": target_income,
            "Threshold": threshold,
            "Correct": correct_h0,
            "Simulation": simulation + 1

        })

        # ======================================
        # H1: Target individual is present
        # ======================================

        observed_h1 = laplace_mechanism(
            mean_h1,
            sensitivity,
            epsilon,
            noise_h1_rng
        )

        predicted_h1, threshold = classify_output(
            observed_h1,
            mean_h0,
            mean_h1
        )

        correct_h1 = int(predicted_h1 == 1)

        attack_results.append({

            "Hypothesis": "H1",
            "True Hypothesis": 1,
            "Predicted Hypothesis": predicted_h1,
            "Observed Output": observed_h1,
            "Mean H0": mean_h0,
            "Mean H1": mean_h1,
            "Target Income": target_income,
            "Threshold": threshold,
            "Correct": correct_h1,
            "Simulation": simulation + 1

        })

    attack_df = pd.DataFrame(attack_results)

    # ======================================
    # EVALUATE H0 AND H1 SEPARATELY
    # ======================================

    h0_results = attack_df[
        attack_df["Hypothesis"] == "H0"
    ]

    h1_results = attack_df[
        attack_df["Hypothesis"] == "H1"
    ]

    successes_h0 = int(h0_results["Correct"].sum())
    successes_h1 = int(h1_results["Correct"].sum())

    accuracy_h0 = (
        successes_h0 / SIMULATIONS_PER_HYPOTHESIS
    )

    accuracy_h1 = (
        successes_h1 / SIMULATIONS_PER_HYPOTHESIS
    )

    # ======================================
    # COMBINED EQUALLY WEIGHTED ACCURACY
    # ======================================

    total_successes = successes_h0 + successes_h1

    total_simulations = (
        2 * SIMULATIONS_PER_HYPOTHESIS
    )

    combined_accuracy = (
        total_successes / total_simulations
    )

    # ======================================
    # CONFIDENCE INTERVALS
    # ======================================

    ci_h0_lower, ci_h0_upper = (
        wilson_confidence_interval(
            successes_h0,
            SIMULATIONS_PER_HYPOTHESIS
        )
    )

    ci_h1_lower, ci_h1_upper = (
        wilson_confidence_interval(
            successes_h1,
            SIMULATIONS_PER_HYPOTHESIS
        )
    )

    ci_lower, ci_upper = wilson_confidence_interval(
        total_successes,
        total_simulations
    )

    # ======================================
    # THEORETICAL PRIVACY BOUND
    # ======================================

    theoretical_bound = calculate_privacy_bound(
        epsilon
    )

    # ======================================
    # SUMMARY
    # ======================================

    summary_result = {

        "Dataset Size": n,
        "Epsilon": epsilon,

        "Sensitivity": sensitivity,
        "Noise Scale": noise_scale,

        "H0 Accuracy": accuracy_h0,
        "H1 Accuracy": accuracy_h1,

        "Combined Attack Accuracy": combined_accuracy,

        "Theoretical Privacy Bound": theoretical_bound,

        "H0 CI Lower": ci_h0_lower,
        "H0 CI Upper": ci_h0_upper,

        "H1 CI Lower": ci_h1_lower,
        "H1 CI Upper": ci_h1_upper,

        "Accuracy CI Lower": ci_lower,
        "Accuracy CI Upper": ci_upper,

        "Successful Attacks H0": successes_h0,
        "Successful Attacks H1": successes_h1,

        "Total Successful Attacks": total_successes,
        "Total Simulations": total_simulations

    }

    return summary_result, attack_df


# ==========================================
# 11. CREATE PLOTS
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
            subset["Combined Attack Accuracy"],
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
    plt.ylabel("Combined Attack Accuracy")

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

    # ======================================
    # ADDITIONAL PLOT: H0 AND H1 ACCURACY
    # ======================================

    for n in DATASET_SIZES:

        subset = results_df[
            results_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        plt.figure(figsize=(9, 6))

        plt.plot(
            subset["Epsilon"],
            subset["H0 Accuracy"],
            marker="o",
            label="H0 Accuracy"
        )

        plt.plot(
            subset["Epsilon"],
            subset["H1 Accuracy"],
            marker="s",
            label="H1 Accuracy"
        )

        plt.axhline(
            y=0.5,
            color="grey",
            linestyle=":",
            label="Random Guessing (50%)"
        )

        plt.title(
            f"Membership Inference by Hypothesis (n={n})"
        )

        plt.xlabel("Privacy Parameter (Epsilon)")
        plt.ylabel("Classification Accuracy")

        plt.xticks(EPSILON_VALUES)
        plt.ylim(0.45, 1.0)

        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"hypothesis_accuracy_n_{n}.png",
            dpi=300
        )

        plt.close()


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)
    print(" DIFFERENTIAL PRIVACY - MEMBERSHIP INFERENCE")
    print("=" * 65)

    # Separate random number generators
    seed_sequence = np.random.SeedSequence(RANDOM_SEED)

    (
        data_seed,
        noise_h0_seed,
        noise_h1_seed
    ) = seed_sequence.spawn(3)

    data_rng = np.random.default_rng(data_seed)

    noise_h0_rng = np.random.default_rng(
        noise_h0_seed
    )

    noise_h1_rng = np.random.default_rng(
        noise_h1_seed
    )

    summary_results = []
    all_attack_results = []

    # Run all parameter combinations
    for n in DATASET_SIZES:

        print(f"\nDataset Size: {n}")

        for epsilon in EPSILON_VALUES:

            print(f"\nRunning epsilon = {epsilon}")

            summary, details = run_attack_simulation(
                n,
                epsilon,
                data_rng,
                noise_h0_rng,
                noise_h1_rng
            )

            summary_results.append(summary)

            details["Dataset Size"] = n
            details["Epsilon"] = epsilon

            all_attack_results.append(details)

            print(
                f"H0 Accuracy: "
                f"{summary['H0 Accuracy']:.4f}"
            )

            print(
                f"H1 Accuracy: "
                f"{summary['H1 Accuracy']:.4f}"
            )

            print(
                f"Combined Accuracy: "
                f"{summary['Combined Attack Accuracy']:.4f}"
            )

            print(
                f"Theoretical Bound: "
                f"{summary['Theoretical Privacy Bound']:.4f}"
            )

    # ======================================
    # CONVERT RESULTS INTO DATAFRAMES
    # ======================================

    summary_df = pd.DataFrame(summary_results)

    details_df = pd.concat(
        all_attack_results,
        ignore_index=True
    )

    # ======================================
    # DISPLAY SUMMARY
    # ======================================

    print("\nMEMBERSHIP INFERENCE RESULTS")
    print("=" * 65)

    print(
        summary_df.round(4).to_string(index=False)
    )

    # ======================================
    # SAVE RESULTS
    # ======================================

    summary_df.to_csv(
        RESULTS_DIR / "membership_summary.csv",
        index=False
    )

    details_df.to_csv(
        RESULTS_DIR / "membership_results.csv",
        index=False
    )

    # ======================================
    # GENERATE PLOTS
    # ======================================

    create_attack_plots(summary_df)

    print("\nSimulation completed successfully.")

    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")

    print("\nTotal parameter combinations:", len(summary_df))

    print(
        "Total attack trials:",
        len(details_df)
    )


if __name__ == "__main__":
    main()
