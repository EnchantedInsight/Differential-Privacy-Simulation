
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

BOOTSTRAP_REPETITIONS = 5000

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

    The query is the arithmetic mean of values
    bounded between LOWER_BOUND and UPPER_BOUND.
    """

    return (UPPER_BOUND - LOWER_BOUND) / n


# ==========================================
# 5. LAPLACE MECHANISM
# ==========================================

def laplace_mechanism(
    true_mean,
    sensitivity,
    epsilon,
    rng
):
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

    The bound is:

    exp(epsilon) / (1 + exp(epsilon))
    """

    return 1 / (1 + np.exp(-epsilon))


# ==========================================
# 7. CLASSIFICATION DECISION
# ==========================================

def classify_output(
    observed_output,
    mean_h0,
    mean_h1,
    rng
):
    """
    Classifies an observed output using the optimal
    midpoint threshold for two Laplace distributions
    with identical noise scales.

    If both means are identical, the attacker
    randomly guesses to avoid systematic bias.
    """

    threshold = (mean_h0 + mean_h1) / 2

    if np.isclose(mean_h0, mean_h1):

        predicted_hypothesis = rng.integers(0, 2)

    elif mean_h1 > mean_h0:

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
    Calculates a 95% Wilson confidence interval
    for a binomial proportion.
    """

    if trials <= 0:
        raise ValueError("Trials must be greater than zero.")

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
# 9. PAIRED BOOTSTRAP CONFIDENCE INTERVAL
# ==========================================

def paired_bootstrap_confidence_interval(
    correct_h0,
    correct_h1,
    rng,
    repetitions=BOOTSTRAP_REPETITIONS
):
    """
    Calculates a 95% paired bootstrap confidence
    interval for the combined attack accuracy.

    H0 and H1 results from the same neighbouring
    dataset pair remain together during resampling.

    This accounts for the dependence between the
    two observations belonging to each dataset pair.
    """

    pair_accuracies = (
        correct_h0 + correct_h1
    ) / 2

    bootstrap_accuracies = np.empty(repetitions)

    number_of_pairs = len(pair_accuracies)

    for i in range(repetitions):

        indices = rng.integers(
            0,
            number_of_pairs,
            size=number_of_pairs
        )

        bootstrap_accuracies[i] = np.mean(
            pair_accuracies[indices]
        )

    lower = np.percentile(
        bootstrap_accuracies,
        2.5
    )

    upper = np.percentile(
        bootstrap_accuracies,
        97.5
    )

    return lower, upper


# ==========================================
# 10. GENERATE NEIGHBOURING DATASET PAIR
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
# 11. RUN ATTACK SIMULATIONS
# ==========================================

def run_attack_simulation(
    n,
    epsilon,
    data_rng,
    noise_h0_rng,
    noise_h1_rng,
    bootstrap_rng
):
    """
    Runs exactly 1000 simulations under H0
    and another 1000 simulations under H1.

    Each iteration generates one neighbouring
    dataset pair and evaluates both hypotheses.

    Total: 2000 attack observations per
    parameter combination.
    """

    sensitivity = calculate_sensitivity(n)

    noise_scale = sensitivity / epsilon

    attack_results = []

    correct_h0_array = np.empty(
        SIMULATIONS_PER_HYPOTHESIS,
        dtype=int
    )

    correct_h1_array = np.empty(
        SIMULATIONS_PER_HYPOTHESIS,
        dtype=int
    )

    for simulation in range(
        SIMULATIONS_PER_HYPOTHESIS
    ):

        # Generate neighbouring datasets

        mean_h0, mean_h1, target_income = (
            generate_neighbouring_datasets(
                n,
                data_rng
            )
        )

        # ======================================
        # H0: TARGET INDIVIDUAL IS ABSENT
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
            mean_h1,
            noise_h0_rng
        )

        correct_h0 = int(
            predicted_h0 == 0
        )

        correct_h0_array[simulation] = correct_h0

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
        # H1: TARGET INDIVIDUAL IS PRESENT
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
            mean_h1,
            noise_h1_rng
        )

        correct_h1 = int(
            predicted_h1 == 1
        )

        correct_h1_array[simulation] = correct_h1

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

    successes_h0 = int(
        np.sum(correct_h0_array)
    )

    successes_h1 = int(
        np.sum(correct_h1_array)
    )

    accuracy_h0 = (
        successes_h0 / SIMULATIONS_PER_HYPOTHESIS
    )

    accuracy_h1 = (
        successes_h1 / SIMULATIONS_PER_HYPOTHESIS
    )


    # ======================================
    # COMBINED EQUALLY WEIGHTED ACCURACY
    # ======================================

    total_successes = (
        successes_h0 + successes_h1
    )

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

    ci_lower, ci_upper = (
        paired_bootstrap_confidence_interval(
            correct_h0_array,
            correct_h1_array,
            bootstrap_rng
        )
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
# 12. CREATE COMBINED ATTACK PLOT
# ==========================================

def create_attack_plots(results_df):
    """
    Creates plots comparing empirical attack
    accuracy with the theoretical privacy bound.

    Includes confidence intervals for the
    combined attack accuracy.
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

    plt.title(
        "Membership Inference Attack Accuracy"
    )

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


# ==========================================
# 13. CREATE H0 AND H1 PLOTS
# ==========================================

def create_hypothesis_plots(results_df):
    """
    Creates separate plots for H0 and H1
    classification accuracy for each dataset size.
    """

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
# 14. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)

    print(
        " DIFFERENTIAL PRIVACY - MEMBERSHIP INFERENCE"
    )

    print("=" * 65)

    print(
        "\nSimulations per hypothesis:",
        SIMULATIONS_PER_HYPOTHESIS
    )

    print(
        "Total simulations per parameter combination:",
        2 * SIMULATIONS_PER_HYPOTHESIS
    )

    print(
        "Bootstrap repetitions:",
        BOOTSTRAP_REPETITIONS
    )


    # ======================================
    # SEPARATE RANDOM NUMBER GENERATORS
    # ======================================

    seed_sequence = np.random.SeedSequence(
        RANDOM_SEED
    )

    (
        data_seed,
        noise_h0_seed,
        noise_h1_seed,
        bootstrap_seed
    ) = seed_sequence.spawn(4)

    data_rng = np.random.default_rng(
        data_seed
    )

    noise_h0_rng = np.random.default_rng(
        noise_h0_seed
    )

    noise_h1_rng = np.random.default_rng(
        noise_h1_seed
    )

    bootstrap_rng = np.random.default_rng(
        bootstrap_seed
    )


    # ======================================
    # INITIALIZE RESULT COLLECTIONS
    # ======================================

    summary_results = []

    all_attack_results = []


    # ======================================
    # RUN ALL PARAMETER COMBINATIONS
    # ======================================

    for n in DATASET_SIZES:

        print("\n" + "=" * 65)

        print(f"DATASET SIZE: {n}")

        print("=" * 65)

        for epsilon in EPSILON_VALUES:

            print(
                f"\nRunning epsilon = {epsilon}"
            )

            summary, details = run_attack_simulation(
                n,
                epsilon,
                data_rng,
                noise_h0_rng,
                noise_h1_rng,
                bootstrap_rng
            )

            summary_results.append(summary)

            details["Dataset Size"] = n

            details["Epsilon"] = epsilon

            all_attack_results.append(details)


            # ==================================
            # DISPLAY CURRENT RESULTS
            # ==================================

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

            print(
                f"95% Bootstrap CI: "
                f"[{summary['Accuracy CI Lower']:.4f}, "
                f"{summary['Accuracy CI Upper']:.4f}]"
            )


    # ======================================
    # CONVERT RESULTS INTO DATAFRAMES
    # ======================================

    summary_df = pd.DataFrame(
        summary_results
    )

    details_df = pd.concat(
        all_attack_results,
        ignore_index=True
    )


    # ======================================
    # DISPLAY SUMMARY
    # ======================================

    print("\n")

    print("=" * 65)

    print("MEMBERSHIP INFERENCE RESULTS")

    print("=" * 65)

    print(
        summary_df.round(4).to_string(index=False)
    )


    # ======================================
    # SAVE SUMMARY RESULTS
    # ======================================

    summary_df.to_csv(
        RESULTS_DIR / "membership_summary.csv",
        index=False
    )


    # ======================================
    # SAVE INDIVIDUAL ATTACK RESULTS
    # ======================================

    details_df.to_csv(
        RESULTS_DIR / "membership_results.csv",
        index=False
    )


    # ======================================
    # GENERATE PLOTS
    # ======================================

    create_attack_plots(
        summary_df
    )

    create_hypothesis_plots(
        summary_df
    )


    # ======================================
    # FINAL INFORMATION
    # ======================================

    print("\n")

    print("=" * 65)

    print("SIMULATION COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print(
        f"\nSummary results saved to: {RESULTS_DIR}"
    )

    print(
        f"Individual results saved to: {RESULTS_DIR}"
    )

    print(
        f"Plots saved to: {PLOTS_DIR}"
    )

    print(
        "\nTotal parameter combinations:",
        len(summary_df)
    )

    print(
        "Total attack trials:",
        len(details_df)
    )

    print(
        "Expected total attack trials:",
        len(DATASET_SIZES)
        * len(EPSILON_VALUES)
        * 2
        * SIMULATIONS_PER_HYPOTHESIS
    )


# ==========================================
# 15. EXECUTE MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    main()