
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ==========================================
# 1. EXPERIMENTAL PARAMETERS
# ==========================================

DATASET_SIZES = [100, 1000, 10000]

EPSILON_VALUES = [0.1, 0.5, 1, 2, 5]

LOWER_BOUND = 1000
UPPER_BOUND = 6000

# Tolerance for numerical comparisons
TOLERANCE = 1e-10


# ==========================================
# 2. INPUT AND OUTPUT DIRECTORIES
# ==========================================

UTILITY_FILE = Path(
    "results/utility/utility_summary.csv"
)

MEMBERSHIP_FILE = Path(
    "results/membership_inference/membership_summary.csv"
)

RESULTS_DIR = Path("results/tradeoff")
PLOTS_DIR = Path("plots/tradeoff")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. LOAD EXPERIMENTAL RESULTS
# ==========================================

def load_results():

    if not UTILITY_FILE.exists():
        raise FileNotFoundError(
            f"Utility results not found: {UTILITY_FILE}"
        )

    if not MEMBERSHIP_FILE.exists():
        raise FileNotFoundError(
            f"Membership results not found: {MEMBERSHIP_FILE}"
        )

    utility_df = pd.read_csv(UTILITY_FILE)

    membership_df = pd.read_csv(MEMBERSHIP_FILE)

    print("\nLoaded experimental results.")

    print(
        f"Utility observations: {len(utility_df)}"
    )

    print(
        f"Membership observations: {len(membership_df)}"
    )

    return utility_df, membership_df


# ==========================================
# 4. VALIDATE EXPERIMENTAL RESULTS
# ==========================================

def validate_results(utility_df, membership_df):

    required_utility_columns = [
        "Dataset Size",
        "Epsilon",
        "MAE",
        "MSE",
        "Standard Deviation",
        "Bias",
        "Sensitivity"
    ]

    required_membership_columns = [
        "Dataset Size",
        "Epsilon",
        "Combined Attack Accuracy",
        "Theoretical Privacy Bound",
        "Accuracy CI Lower",
        "Accuracy CI Upper",
        "Sensitivity"
    ]

    for column in required_utility_columns:

        if column not in utility_df.columns:
            raise ValueError(
                f"Missing utility column: {column}"
            )

    for column in required_membership_columns:

        if column not in membership_df.columns:
            raise ValueError(
                f"Missing membership column: {column}"
            )

    # Check duplicate parameter combinations

    if utility_df.duplicated(
        subset=["Dataset Size", "Epsilon"]
    ).any():

        raise ValueError(
            "Duplicate parameter combinations in utility results."
        )

    if membership_df.duplicated(
        subset=["Dataset Size", "Epsilon"]
    ).any():

        raise ValueError(
            "Duplicate parameter combinations in membership results."
        )

    # Check expected parameter combinations

    expected = {
        (n, epsilon)
        for n in DATASET_SIZES
        for epsilon in EPSILON_VALUES
    }

    utility_combinations = set(
        zip(
            utility_df["Dataset Size"],
            utility_df["Epsilon"]
        )
    )

    membership_combinations = set(
        zip(
            membership_df["Dataset Size"],
            membership_df["Epsilon"]
        )
    )

    if utility_combinations != expected:

        raise ValueError(
            "Utility results do not contain exactly "
            "the expected parameter combinations."
        )

    if membership_combinations != expected:

        raise ValueError(
            "Membership results do not contain exactly "
            "the expected parameter combinations."
        )

    # Check sensitivity consistency

    merged_sensitivity = utility_df[
        ["Dataset Size", "Epsilon", "Sensitivity"]
    ].merge(
        membership_df[
            ["Dataset Size", "Epsilon", "Sensitivity"]
        ],
        on=["Dataset Size", "Epsilon"],
        suffixes=("_Utility", "_Membership"),
        validate="one_to_one"
    )

    if not np.allclose(
        merged_sensitivity["Sensitivity_Utility"],
        merged_sensitivity["Sensitivity_Membership"],
        rtol=0,
        atol=TOLERANCE
    ):

        raise ValueError(
            "Sensitivity differs between the two experiments."
        )

    # Check valid attack accuracy values

    if not membership_df[
        "Combined Attack Accuracy"
    ].between(0, 1).all():

        raise ValueError(
            "Attack accuracy must be between 0 and 1."
        )

    print("\nValidation successful.")

    print(
        f"Validated parameter combinations: {len(expected)}"
    )


# ==========================================
# 5. MERGE UTILITY AND MEMBERSHIP RESULTS
# ==========================================

def merge_results(utility_df, membership_df):

    combined_df = utility_df.merge(
        membership_df,
        on=["Dataset Size", "Epsilon"],
        how="inner",
        suffixes=("_Utility", "_Membership"),
        validate="one_to_one"
    )

    combined_df = combined_df.sort_values(
        ["Dataset Size", "Epsilon"]
    ).reset_index(drop=True)

    # Calculate attack advantage above random guessing

    combined_df["Attack Advantage"] = (
        combined_df["Combined Attack Accuracy"] - 0.5
    )

    # Calculate relative MAE compared with income range

    combined_df["Relative MAE (%)"] = (
        combined_df["MAE"] /
        (UPPER_BOUND - LOWER_BOUND)
    ) * 100

    # Calculate relative MSE compared with squared income range

    combined_df["Relative MSE (%)"] = (
        combined_df["MSE"] /
        (UPPER_BOUND - LOWER_BOUND) ** 2
    ) * 100

    print("\nUtility and membership results merged.")

    return combined_df


# ==========================================
# 6. CREATE PRIVACY-UTILITY TRADE-OFF PLOT
# ==========================================

def create_tradeoff_plot(combined_df):

    plt.figure(figsize=(10, 7))

    colors = {
        100: "tab:blue",
        1000: "tab:orange",
        10000: "tab:green"
    }

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        plt.plot(
            subset["MAE"],
            subset["Combined Attack Accuracy"],
            marker="o",
            markersize=7,
            linewidth=1.8,
            color=colors[n],
            label=f"Dataset n={n}"
        )

        # Label individual epsilon values

        for _, row in subset.iterrows():

            plt.annotate(
                f"ε={row['Epsilon']}",
                (
                    row["MAE"],
                    row["Combined Attack Accuracy"]
                ),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=8
            )

    # Random guessing reference

    plt.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        linewidth=1.5,
        label="Random Guessing (50%)"
    )

    plt.title(
        "Privacy-Utility Trade-off: "
        "MAE vs Membership Inference Accuracy"
    )

    plt.xlabel(
        "Mean Absolute Error (MAE) - Lower is Better"
    )

    plt.ylabel(
        "Membership Inference Attack Accuracy"
    )

    plt.ylim(0.45, 1.0)

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "privacy_utility_tradeoff_mae.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 7. CREATE MSE TRADE-OFF PLOT
# ==========================================

def create_mse_tradeoff_plot(combined_df):

    plt.figure(figsize=(10, 7))

    colors = {
        100: "tab:blue",
        1000: "tab:orange",
        10000: "tab:green"
    }

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        plt.plot(
            subset["MSE"],
            subset["Combined Attack Accuracy"],
            marker="o",
            markersize=7,
            color=colors[n],
            label=f"Dataset n={n}"
        )

        for _, row in subset.iterrows():

            plt.annotate(
                f"ε={row['Epsilon']}",
                (
                    row["MSE"],
                    row["Combined Attack Accuracy"]
                ),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=8
            )

    plt.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        label="Random Guessing (50%)"
    )

    plt.title(
        "Privacy-Utility Trade-off: "
        "MSE vs Membership Inference Accuracy"
    )

    plt.xlabel(
        "Mean Squared Error (MSE) - Lower is Better"
    )

    plt.ylabel(
        "Membership Inference Attack Accuracy"
    )

    plt.ylim(0.45, 1.0)

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "privacy_utility_tradeoff_mse.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 8. CREATE EPSILON COMPARISON PLOTS
# ==========================================

def create_epsilon_plots(combined_df):

    # --------------------------------------
    # Plot 1: MAE against Epsilon
    # --------------------------------------

    plt.figure(figsize=(9, 6))

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        plt.plot(
            subset["Epsilon"],
            subset["MAE"],
            marker="o",
            label=f"n={n}"
        )

    plt.title("Utility: MAE vs Epsilon")

    plt.xlabel("Privacy Parameter (Epsilon)")
    plt.ylabel("Mean Absolute Error (MAE)")

    plt.xticks(EPSILON_VALUES)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "mae_vs_epsilon.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------
    # Plot 2: Attack Accuracy against Epsilon
    # --------------------------------------

    plt.figure(figsize=(9, 6))

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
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
            alpha=0.12
        )

    # Theoretical privacy bound

    theoretical_values = [
        1 / (1 + np.exp(-epsilon))
        for epsilon in EPSILON_VALUES
    ]

    plt.plot(
        EPSILON_VALUES,
        theoretical_values,
        linestyle="--",
        color="black",
        marker="x",
        label="Theoretical Privacy Bound"
    )

    plt.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        label="Random Guessing (50%)"
    )

    plt.title("Membership Inference Accuracy vs Epsilon")

    plt.xlabel("Privacy Parameter (Epsilon)")
    plt.ylabel("Attack Accuracy")

    plt.xticks(EPSILON_VALUES)
    plt.ylim(0.45, 1.0)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "attack_accuracy_vs_epsilon.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 9. CREATE COMBINED RESULTS TABLE
# ==========================================

def save_combined_results(combined_df):

    output_file = (
        RESULTS_DIR / "privacy_utility_combined.csv"
    )

    combined_df.to_csv(
        output_file,
        index=False
    )

    print("\nCombined results saved.")

    print(
        combined_df[
            [
                "Dataset Size",
                "Epsilon",
                "MAE",
                "MSE",
                "Combined Attack Accuracy",
                "Theoretical Privacy Bound",
                "Attack Advantage"
            ]
        ].round(4).to_string(index=False)
    )


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 65)
    print(" PRIVACY-UTILITY TRADE-OFF ANALYSIS")
    print("=" * 65)

    # Load original experiment results

    utility_df, membership_df = load_results()

    # Validate experimental results

    validate_results(
        utility_df,
        membership_df
    )

    # Merge both experiments

    combined_df = merge_results(
        utility_df,
        membership_df
    )

    # Save combined CSV

    save_combined_results(combined_df)

    # Generate plots

    create_tradeoff_plot(combined_df)

    create_mse_tradeoff_plot(combined_df)

    create_epsilon_plots(combined_df)

    print("\n" + "=" * 65)
    print(" TRADE-OFF ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"\nCombined results: {RESULTS_DIR}")
    print(f"Generated plots: {PLOTS_DIR}")

    print(
        f"\nTotal merged parameter combinations: "
        f"{len(combined_df)}"
    )


if __name__ == "__main__":
    main()
