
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
# UTILITY QUALITY SCORE PARAMETERS
# ==========================================

UQS_TOLERANCE = 0.000001  # 0.0001 % relative error
UQS_HALF_POINT = 0.10     # 10 % relative error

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

def set_smart_limits(ax, x_values, y_values, x_padding=0.12):

    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)

    x_values = x_values[np.isfinite(x_values)]
    y_values = y_values[np.isfinite(y_values)]

    if len(x_values) > 0:

        x_min = np.min(x_values)
        x_max = np.max(x_values)

        x_range = x_max - x_min

        if x_range == 0:
            x_range = max(abs(x_min), 1.0)

        ax.set_xlim(
            x_min - x_range * x_padding,
            x_max + x_range * x_padding
        )

    if len(y_values) > 0:

        y_min = np.min(y_values)
        y_max = np.max(y_values)

        y_range = y_max - y_min

        if y_range == 0:
            y_range = 0.1

        lower = min(0.5, y_min - y_range * 0.15)
        upper = y_max + y_range * 0.20

        ax.set_ylim(
            max(0, lower),
            min(1, upper)
        )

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

    # Utility Quality Score (UQS)

    income_range = UPPER_BOUND - LOWER_BOUND

    combined_df["Utility Quality Score"] = (
        100 * np.exp(-combined_df["MAE"] / income_range)
    )

    # --------------------------------------
    # Proposed Exponential Utility Quality Score
    # --------------------------------------

    # Relative MAE based on original mean income

    combined_df["Relative MAE Income"] = (
        combined_df["MAE"] /
        combined_df["True Mean"]
    )

    # Calculate Utility Quality Score

    combined_df["Utility Quality Score"] = (
        100 * np.exp(
            -np.log(2) *
            np.maximum(
                0,
                combined_df["Relative MAE Income"] - UQS_TOLERANCE
            ) / UQS_HALF_POINT
        )
    )

    print("\nUtility and membership results merged.")

    return combined_df

def annotate_epsilon_points(ax, subset, x_column, y_column):

    offsets = [
        (0, 12),
        (0, -18),
        (12, 8),
        (-12, 8),
        (12, -16),
        (-12, -16),
        (0, 22),
        (0, -28),
    ]

    for i, (_, row) in enumerate(subset.iterrows()):

        offset = offsets[i % len(offsets)]

        ax.annotate(
            f"ε={row['Epsilon']}",
            xy=(
                row[x_column],
                row[y_column]
            ),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.2",
                fc="white",
                ec="none",
                alpha=0.75
            ),
            arrowprops=dict(
                arrowstyle="-",
                color="grey",
                alpha=0.5,
                linewidth=0.7
            )
        )

# ==========================================
# 6. CREATE PRIVACY-UTILITY TRADE-OFF PLOT
# ==========================================

def annotate_points_without_overlap(
    ax,
    subset,
    x_column,
    y_column,
    dataset_index
):

    offsets = {
        0: [18, -22, 32, -36, 46],
        1: [-18, 22, -32, 36, -46],
        2: [30, -30, 45, -45, 60]
    }

    annotations = []

    for i, (_, row) in enumerate(subset.iterrows()):

        x = row[x_column]
        y = row[y_column]

        vertical_offset = offsets[dataset_index][i]

        annotation = ax.annotate(
            f"ε={row['Epsilon']}",
            xy=(x, y),
            xytext=(35, vertical_offset),
            textcoords="offset points",

            fontsize=8,
            rotation=0,
            ha="left",
            va="center",

            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                edgecolor="grey",
                alpha=0.95
            ),

            arrowprops=dict(
                arrowstyle="-",
                color="grey",
                alpha=0.6,
                linewidth=0.7
            )
        )

        annotations.append(annotation)

    return annotations

def create_tradeoff_plot(combined_df):

    fig, ax = plt.subplots(figsize=(15, 9))

    colors = {
        100: "tab:blue",
        1000: "tab:orange",
        10000: "tab:green"
    }

    markers = {
        100: "o",
        1000: "s",
        10000: "^"
    }

    all_mae = []
    all_accuracy = []

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        x = subset["MAE"].values
        y = subset["Combined Attack Accuracy"].values

        all_mae.extend(x)
        all_accuracy.extend(y)

        ax.plot(
            x,
            y,
            marker=markers[n],
            markersize=9,
            linewidth=2,
            color=colors[n],
            label=f"Dataset n={n}",
            alpha=0.85
        )

        ax.scatter(
            x,
            y,
            color=colors[n],
            marker=markers[n],
            s=75,
            edgecolors="black",
            linewidths=0.6,
            zorder=4
        )

        # Position epsilon labels

        annotate_points_without_overlap(
            ax,
            subset,
            "MAE",
            "Combined Attack Accuracy",
            DATASET_SIZES.index(n)
        )

    # Random guessing reference

    ax.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        linewidth=1.8,
        label="Random Guessing (50%)"
    )

    # Logarithmic MAE axis
    ax.set_xscale("log")

    # X-axis limits for logarithmic scale
    positive_mae = np.array(all_mae)
    positive_mae = positive_mae[positive_mae > 0]

    ax.set_xlim(
        positive_mae.min() / 1.5,
        positive_mae.max() * 1.5
    )

    # Dynamic Y-axis
    y_min = min(all_accuracy)
    y_max = max(all_accuracy)

    y_range = max(y_max - y_min, 0.05)

    ax.set_ylim(
        max(0, min(0.5, y_min - 0.15 * y_range)),
        min(1, y_max + 0.20 * y_range)
    )

    ax.set_title(
        "Privacy-Utility Trade-off:\n"
        "MAE vs Membership Inference Accuracy",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel(
        "Mean Absolute Error (MAE) - Lower is Better",
        fontsize=12
    )

    ax.set_ylabel(
        "Membership Inference Attack Accuracy",
        fontsize=12
    )

    ax.legend(
        fontsize=10,
        loc="best"
    )

    ax.grid(
        True,
        which="both",
        linestyle="--",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "privacy_utility_tradeoff_mae.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ==========================================
# 7. CREATE MSE TRADE-OFF PLOT
# ==========================================

def create_mse_tradeoff_plot(combined_df):

    fig, ax = plt.subplots(figsize=(11, 7))

    colors = {
        100: "tab:blue",
        1000: "tab:orange",
        10000: "tab:green"
    }

    all_accuracy = []

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        # Logarithmic scale requires positive values

        subset = subset[subset["MSE"] > 0]

        all_accuracy.extend(
            subset["Combined Attack Accuracy"].values
        )

        ax.plot(
            subset["MSE"],
            subset["Combined Attack Accuracy"],
            marker="o",
            markersize=8,
            linewidth=2,
            color=colors[n],
            label=f"Dataset n={n}"
        )

        annotate_epsilon_points(
            ax,
            subset,
            "MSE",
            "Combined Attack Accuracy"
        )

    ax.set_xscale("log")

    ax.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        linewidth=1.5,
        label="Random Guessing (50%)"
    )

    # Automatic Y-axis scaling

    y_min = min(all_accuracy)
    y_max = max(all_accuracy)

    y_range = max(y_max - y_min, 0.05)

    ax.set_ylim(
        max(0, min(0.5, y_min - 0.15 * y_range)),
        min(1, y_max + 0.20 * y_range)
    )

    ax.set_title(
        "Privacy-Utility Trade-off:\nMSE vs Membership Inference Accuracy",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Mean Squared Error (MSE) - Logarithmic Scale",
        fontsize=11
    )

    ax.set_ylabel(
        "Membership Inference Attack Accuracy",
        fontsize=11
    )

    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "privacy_utility_tradeoff_mse.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ==========================================
# 8. CREATE EPSILON COMPARISON PLOTS
# ==========================================

def create_epsilon_plots(combined_df):


    # --------------------------------------
    # Plot 1: Utility Accuracy against Epsilon
    # --------------------------------------

    plt.figure(figsize=(10, 7))

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        plt.plot(
            subset["Epsilon"],
            subset["Utility Quality Score"],
            marker="o",
            markersize=8,
            linewidth=2,
            label=f"n={n}"
        )

    plt.title("Utility Quality Score vs Epsilon")

    plt.xlabel("Privacy Parameter (Epsilon)")
    plt.ylabel("Utility Quality Score (0–100 points)")

    plt.xticks(EPSILON_VALUES)
    plt.ylim(80, 101)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "utility_quality_score_vs_epsilon.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # Plot 2: Attack Accuracy against Epsilon
    # ======================================

    fig, ax = plt.subplots(figsize=(10, 6))

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        ax.plot(
            subset["Epsilon"],
            subset["Combined Attack Accuracy"],
            marker="o",
            markersize=8,
            linewidth=2,
            label=f"Empirical n={n}"
        )

        ax.fill_between(
            subset["Epsilon"],
            subset["Accuracy CI Lower"],
            subset["Accuracy CI Upper"],
            alpha=0.15
        )

    # Theoretical privacy bound

    theoretical_values = [
        1 / (1 + np.exp(-epsilon))
        for epsilon in EPSILON_VALUES
    ]

    ax.plot(
        EPSILON_VALUES,
        theoretical_values,
        linestyle="--",
        color="black",
        marker="x",
        markersize=8,
        linewidth=2,
        label="Theoretical Privacy Bound"
    )

    ax.axhline(
        y=0.5,
        color="grey",
        linestyle=":",
        linewidth=1.5,
        label="Random Guessing (50%)"
    )

    ax.set_xscale("log")

    ax.set_xticks(EPSILON_VALUES)
    ax.set_xticklabels(
        [str(e) for e in EPSILON_VALUES]
    )

    # Dynamic Y-axis with random guessing reference

    all_values = np.concatenate([
        combined_df["Combined Attack Accuracy"].values,
        combined_df["Accuracy CI Lower"].values,
        combined_df["Accuracy CI Upper"].values,
        np.array(theoretical_values)
    ])

    y_min = np.min(all_values)
    y_max = np.max(all_values)

    y_range = max(y_max - y_min, 0.05)

    ax.set_ylim(
        max(0, min(0.5, y_min - 0.15 * y_range)),
        min(1, y_max + 0.20 * y_range)
    )

    ax.set_title(
        "Membership Inference Accuracy vs Epsilon",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Privacy Parameter (Epsilon)",
        fontsize=11
    )

    ax.set_ylabel(
        "Attack Accuracy",
        fontsize=11
    )

    ax.legend(fontsize=9)
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "attack_accuracy_vs_epsilon.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# CREATE UTILITY QUALITY SCORE PLOT
# ==========================================

def create_utility_quality_plot(combined_df):

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = {
        100: "#2878B5",
        1000: "#E68632",
        10000: "#299D65"
    }

    markers = {
        100: "o",
        1000: "s",
        10000: "^"
    }

    all_scores = []

    for n in DATASET_SIZES:

        subset = combined_df[
            combined_df["Dataset Size"] == n
        ].sort_values("Epsilon")

        scores = subset["Utility Quality Score"].values

        all_scores.extend(scores)

        ax.plot(
            subset["Epsilon"],
            scores,
            marker=markers[n],
            markersize=9,
            linewidth=2.5,
            color=colors[n],
            label=f"Dataset n={n}",
            alpha=0.9,
            zorder=3
        )

        ax.scatter(
            subset["Epsilon"],
            scores,
            color=colors[n],
            marker=markers[n],
            s=85,
            edgecolors="black",
            linewidths=0.7,
            zorder=4
        )

    # --------------------------------------
    # Y-axis scaling
    # --------------------------------------

    y_min = min(all_scores)
    y_max = max(all_scores)

    padding = max((y_max - y_min) * 0.18, 2)

    ax.set_ylim(
        max(0, y_min - padding),
        min(100, y_max + padding)
    )

    ax.set_xticks(EPSILON_VALUES)

    # --------------------------------------
    # Titles and labels
    # --------------------------------------

    ax.set_title(
        "Proposed Exponential Utility Quality Score",
        fontsize=15,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel(
        "Privacy Parameter (Epsilon)",
        fontsize=12
    )

    ax.set_ylabel(
        "Utility Quality Score (UQS) - Points",
        fontsize=12
    )


    # --------------------------------------
    # Formula definition box
    # --------------------------------------

    from matplotlib.offsetbox import (
        AnchoredOffsetbox,
        VPacker,
        TextArea
    )

    # Main formula (larger font)
    formula1 = TextArea(
        r"$UQS = 100 \cdot e^{-\ln(2)\cdot"
        r"\frac{\max(0,r-r_0)}{r_{50}}}$",
        textprops=dict(fontsize=16)
    )

    # Relative MAE formula (larger font)
    formula2 = TextArea(
        r"$r = \frac{MAE}{\bar{x}_{original}}$",
        textprops=dict(fontsize=16)
    )

    # Parameters
    parameters = TextArea(
        r"$r_0 = 0.000001 \qquad r_{50} = 0.10$",
        textprops=dict(fontsize=11)
    )

    # Explanation
    explanation = TextArea(
        "100 points: Relative MAE <= 0.0001 %\n"
        "50 points: Approximately 10% relative MAE",
        textprops=dict(fontsize=10)
    )

    # Combine all text elements
    formula_box_content = VPacker(
        children=[
            formula1,
            formula2,
            parameters,
            explanation
        ],
        align="right",
        pad=5,
        sep=8
    )

    # Create formula box
    anchored_box = AnchoredOffsetbox(
        loc="lower right",
        child=formula_box_content,
        pad=0.6,
        borderpad=0.8,
        frameon=True,
        bbox_to_anchor=(0.98, 0.30),
        bbox_transform=ax.transAxes
    )

    anchored_box.patch.set_facecolor("white")
    anchored_box.patch.set_edgecolor("grey")
    anchored_box.patch.set_alpha(0.96)
    anchored_box.patch.set_linewidth(1)

    ax.add_artist(anchored_box)

    # --------------------------------------
    # Legend and grid
    # --------------------------------------

    ax.legend(
        fontsize=10,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.03),
        frameon=True,
        framealpha=0.95
    )

    ax.grid(
        True,
        linestyle="--",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    fig.savefig(
        PLOTS_DIR / "utility_quality_score_vs_epsilon.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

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
                "Attack Advantage",
                "Relative MAE Income",
                "Utility Quality Score"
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

    create_utility_quality_plot(combined_df)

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
