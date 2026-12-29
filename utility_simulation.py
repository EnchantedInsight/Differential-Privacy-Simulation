
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
# 2. DATA GENERATION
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
# 3. CALCULATE TRUE MEAN
# ==========================================

def calculate_mean(data):
    """
    Calculates the arithmetic mean of a dataset.
    """

    return np.mean(data)


# ==========================================
# 4. CALCULATE SENSITIVITY
# ==========================================

def calculate_sensitivity(n):
    """
    Calculates the sensitivity bound for the
    Add/Remove adjacency definition.
    """

    sensitivity = (UPPER_BOUND - LOWER_BOUND) / n

    return sensitivity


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

    private_mean = true_mean + noise

    return private_mean


# ==========================================
# 6. ERROR CALCULATION
# ==========================================

def calculate_errors(true_mean, private_results):
    """
    Calculates MAE, MSE and standard deviation
    of the observed errors.
    """

    errors = private_results - true_mean

    mae = np.mean(np.abs(errors))
    mse = np.mean(errors ** 2)
    standard_deviation = np.std(errors, ddof=1)

    return mae, mse, standard_deviation


# ==========================================
# 7. BOOTSTRAP CONFIDENCE INTERVAL
# ==========================================

def bootstrap_mae_ci(true_mean, private_results,
                     rng, repetitions=2000):
    """
    Calculates a 95% bootstrap confidence interval
    for the estimated MAE.
    """

    errors = np.abs(private_results - true_mean)

    bootstrap_means = []

    for _ in range(repetitions):

        sample = rng.choice(
            errors,
            size=len(errors),
            replace=True
        )

        bootstrap_means.append(np.mean(sample))

    lower_ci = np.percentile(bootstrap_means, 2.5)
    upper_ci = np.percentile(bootstrap_means, 97.5)

    return lower_ci, upper_ci


# ==========================================
# 8. UTILITY SIMULATION
# ==========================================

def run_utility_simulation(n, epsilon, data_rng, noise_rng,
                           bootstrap_rng):
    """
    Runs repeated simulations for one dataset size
    and one epsilon value.
    """

    # Generate synthetic dataset
    data = generate_income_data(n, data_rng)

    # Calculate original mean
    true_mean = calculate_mean(data)

    # Calculate sensitivity
    sensitivity = calculate_sensitivity(n)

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

    # Calculate evaluation metrics
    mae, mse, sd = calculate_errors(
        true_mean,
        private_results
    )

    # Bootstrap confidence interval
    ci_lower, ci_upper = bootstrap_mae_ci(
        true_mean,
        private_results,
        bootstrap_rng
    )

    return {
        "Dataset Size": n,
        "Epsilon": epsilon,
        "Sensitivity": sensitivity,
        "Noise Scale": sensitivity / epsilon,
        "True Mean": true_mean,
        "MAE": mae,
        "MSE": mse,
        "Standard Deviation": sd,
        "MAE CI Lower": ci_lower,
        "MAE CI Upper": ci_upper
    }


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 55)
    print(" DIFFERENTIAL PRIVACY - UTILITY SIMULATION")
    print("=" * 55)

    # Separate random number generators
    seed_sequence = np.random.SeedSequence(RANDOM_SEED)

    data_seed, noise_seed, bootstrap_seed = (
        seed_sequence.spawn(3)
    )

    data_rng = np.random.default_rng(data_seed)
    noise_rng = np.random.default_rng(noise_seed)
    bootstrap_rng = np.random.default_rng(bootstrap_seed)

    results = []

    # Iterate through all parameter combinations
    for n in DATASET_SIZES:

        print(f"\nDataset Size: {n}")

        for epsilon in EPSILON_VALUES:

            print(f"Running epsilon = {epsilon} ...")

            result = run_utility_simulation(
                n,
                epsilon,
                data_rng,
                noise_rng,
                bootstrap_rng
            )

            results.append(result)

    # Convert results into DataFrame
    results_df = pd.DataFrame(results)

    # Display results
    print("\nSIMULATION RESULTS")
    print("=" * 55)

    print(
        results_df.round(3).to_string(index=False)
    )

    # Save results
    results_df.to_csv(
        "utility_results.csv",
        index=False
    )

    print("\nResults saved to utility_results.csv")


if __name__ == "__main__":
    main()
