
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
BOOTSTRAP_REPETITIONS = 2000

RANDOM_SEED = 42


# ==========================================
# 2. OUTPUT DIRECTORIES
# ==========================================

RESULTS_DIR = Path("results/utility")
PLOTS_DIR = Path("plots/utility")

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
# 4. CALCULATE TRUE MEAN
# ==========================================

def calculate_mean(data):
    """
    Calculates the arithmetic mean of a dataset.
    """

    return np.mean(data)


# ==========================================
# 5. CALCULATE SENSITIVITY
# ==========================================

def calculate_sensitivity(n):
    """
    Calculates the sensitivity bound for
    Add/Remove adjacency.

    n represents the larger dataset size
    in a neighbouring dataset pair.
    """

    sensitivity = (UPPER_BOUND - LOWER_BOUND) / n

    return sensitivity


# ==========================================
# 6. LAPLACE MECHANISM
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

    private_mean = true_mean + noise

    return private_mean


# ==========================================
# 7. ERROR CALCULATION
# ==========================================

def calculate_errors(true_mean, private_results):
    """
    Calculates MAE, MSE, standard deviation and bias.
    """

    errors = private_results - true_mean

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)

    standard_deviation = np.std(errors, ddof=1)
    bias = np.mean(errors)

    return mae, mse, standard_deviation, bias


# ==========================================
# 8. THEORETICAL METRICS
# ==========================================

def calculate_theoretical_metrics(scale):
    """
    Calculates theoretical error metrics
    based on the Laplace distribution.
    """

    theoretical_mae = scale
    theoretical_mse = 2 * scale ** 2
    theoretical_sd = np.sqrt(2) * scale
    theoretical_bias = 0

    return (
        theoretical_mae,
        theoretical_mse,
        theoretical_sd,
        theoretical_bias
    )


# ==========================================
# 9. BOOTSTRAP CONFIDENCE INTERVAL
# ==========================================

def bootstrap_mae_ci(true_mean, private_results,
                     rng, repetitions=BOOTSTRAP_REPETITIONS):
    """
    Calculates a 95% bootstrap confidence interval
    for the estimated MAE.
    """

    errors = np.abs(private_results - true_mean)

    bootstrap_means = np.empty(repetitions)

    for i in range(repetitions):

        sample = rng.choice(
            errors,
            size=len(errors),
            replace=True
        )

        bootstrap_means[i] = np.mean(sample)

    lower_ci = np.percentile(bootstrap_means, 2.5)
    upper_ci = np.percentile(bootstrap_means, 97.5)

    return lower_ci, upper_ci


# ==========================================
# 10. UTILITY SIMULATION
# ==========================================

def run_utility_simulation(n, epsilon, data,
                           noise_rng, bootstrap_rng):
    """
    Runs repeated simulations for one dataset size
    and one epsilon value.

    The same fixed dataset is reused for every
    epsilon value belonging to this dataset size.
    """

    # Calculate original mean
    true_mean = calculate_mean(data)

    # Calculate sensitivity
    sensitivity = calculate_sensitivity(n)

    # Calculate noise scale
    scale = sensitivity / epsilon

    # Generate differentially private results
    private_results = []

    for _ in range(SIMULATIONS):

        private_mean = laplace_mechanism(
            true_mean,
            sensitivity,
            epsilon,
            noise_rng
        )

        private_results.append(private_mean)

    private_results = np.array(private_results)

    # Calculate empirical metrics
    mae, mse, sd, bias = calculate_errors(
        true_mean,
        private_results
    )

    # Calculate theoretical metrics
    theoretical_mae, theoretical_mse, theoretical_sd, theoretical_bias = (
        calculate_theoretical_metrics(scale)
    )

    # Bootstrap confidence interval
    ci_lower, ci_upper = bootstrap_mae_ci(
        true_mean,
        private_results,
        bootstrap_rng
    )

    # Store individual simulation results
    detail_results = []

    for i, private_mean in enumerate(private_results):

        detail_results.append({
            "Dataset Size": n,
            "Epsilon": epsilon,
            "Simulation": i + 1,
            "True Mean": true_mean,
            "Private Mean": private_mean,
            "Error": private_mean - true_mean,
            "Absolute Error": abs(private_mean - true_mean)
        })

    # Store aggregated results
    summary_result = {
        "Dataset Size": n,
        "Epsilon": epsilon,
        "Sensitivity": sensitivity,
        "Noise Scale": scale,
        "True Mean": true_mean,

        "MAE": mae,
        "Theoretical MAE": theoretical_mae,
        "MSE": mse,
        "Theoretical MSE": theoretical_mse,

        "Standard Deviation": sd,
        "Theoretical SD": theoretical_sd,

        "Bias": bias,
        "Theoretical Bias": theoretical_bias,

        "MAE CI Lower": ci_lower,
        "MAE CI Upper": ci_upper
    }

    return summary_result, detail_results


# ==========================================
# 11. CREATE PLOTS
# ==========================================

def create_utility_plots(results_df):
    """
    Creates comparison plots for MAE, MSE and
    standard deviation.
    """

    metrics = [
        ("MAE", "Theoretical MAE", "Mean Absolute Error (MAE)"),
        ("MSE", "Theoretical MSE", "Mean Squared Error (MSE)"),
        ("Standard Deviation", "Theoretical SD",
         "Standard Deviation of Errors")
    ]

    for empirical, theoretical, title in metrics:

        plt.figure(figsize=(9, 6))

        for n in DATASET_SIZES:

            subset = results_df[
                results_df["Dataset Size"] == n
            ].sort_values("Epsilon")

            plt.plot(
                subset["Epsilon"],
                subset[empirical],
                marker="o",
                label=f"Empirical n={n}"
            )

            plt.plot(
                subset["Epsilon"],
                subset[theoretical],
                linestyle="--",
                marker="x",
                label=f"Theoretical n={n}"
            )

        plt.title(title)
        plt.xlabel("Privacy Parameter (Epsilon)")
        plt.ylabel(title)

        plt.xticks(EPSILON_VALUES)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        filename = empirical.lower().replace(" ", "_")

        plt.savefig(
            PLOTS_DIR / f"{filename}.png",
            dpi=300
        )

        plt.close()


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 60)
    print(" DIFFERENTIAL PRIVACY - UTILITY SIMULATION")
    print("=" * 60)

    # Separate random number generators
    seed_sequence = np.random.SeedSequence(RANDOM_SEED)

    data_seed, noise_seed, bootstrap_seed = (
        seed_sequence.spawn(3)
    )

    data_rng = np.random.default_rng(data_seed)
    noise_rng = np.random.default_rng(noise_seed)
    bootstrap_rng = np.random.default_rng(bootstrap_seed)

    summary_results = []
    all_detail_results = []

    # Generate one fixed dataset per dataset size
    datasets = {}

    for n in DATASET_SIZES:

        datasets[n] = generate_income_data(n, data_rng)

        print(f"\nGenerated fixed dataset: n={n}")
        print(f"Original mean: {calculate_mean(datasets[n]):.2f} EUR")

    # Run simulations
    for n in DATASET_SIZES:

        print(f"\nDataset Size: {n}")

        for epsilon in EPSILON_VALUES:

            print(f"Running epsilon = {epsilon} ...")

            summary, details = run_utility_simulation(
                n,
                epsilon,
                datasets[n],
                noise_rng,
                bootstrap_rng
            )

            summary_results.append(summary)
            all_detail_results.extend(details)

    # Convert results into DataFrames
    summary_df = pd.DataFrame(summary_results)
    details_df = pd.DataFrame(all_detail_results)

    # Display summary
    print("\nSUMMARY RESULTS")
    print("=" * 60)

    print(summary_df.round(3).to_string(index=False))

    # Save summary results
    summary_df.to_csv(
        RESULTS_DIR / "utility_summary.csv",
        index=False
    )

    # Save individual simulation results
    details_df.to_csv(
        RESULTS_DIR / "utility_results.csv",
        index=False
    )

    # Generate plots
    create_utility_plots(summary_df)

    print("\nSimulation completed successfully.")
    print(f"Summary saved to: {RESULTS_DIR}")
    print(f"Individual results saved to: {RESULTS_DIR}")
    print(f"Plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
