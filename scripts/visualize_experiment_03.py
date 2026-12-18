
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "results"
    / "datasets"
    / "experiment_03_comparison.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD EXPERIMENT DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

required_columns = [
    "method",
    "average_risk",
    "high_risk_percentage",
    "diversity",
    "selection_time_ms",
    "total_time_ms",
]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Required columns are missing from CSV")

methods = ["Random", "Risk-Guided"]

summary = (
    df.groupby("method")[required_columns[1:]]
    .mean()
    .reindex(methods)
)

print("\nEXPERIMENT 03 - VISUALIZATION")
print("====================================")
print(summary.round(2))

# ============================================================
# 3. GRAPH 1 - AVERAGE RISK SCORE
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["average_risk"],
    yerr=df.groupby("method")["average_risk"].std().reindex(methods),
    capsize=6
)

plt.title("Average Risk Score Comparison")
plt.xlabel("Scenario Selection Method")
plt.ylabel("Average Risk Score")
plt.ylim(0, 75)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "experiment_03_average_risk.png",
    dpi=300
)

plt.show()

# ============================================================
# 4. GRAPH 2 - HIGH-RISK SCENARIO PERCENTAGE
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["high_risk_percentage"],
    yerr=df.groupby("method")[
        "high_risk_percentage"
    ].std().reindex(methods),
    capsize=6
)

plt.title("High-Risk Scenario Percentage")
plt.xlabel("Scenario Selection Method")
plt.ylabel("High-Risk Scenarios (%)")
plt.ylim(0, 110)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "experiment_03_high_risk_percentage.png",
    dpi=300
)

plt.show()

# ============================================================
# 5. GRAPH 3 - SCENARIO DIVERSITY
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["diversity"],
    yerr=df.groupby("method")["diversity"].std().reindex(methods),
    capsize=6
)

plt.title("Scenario Diversity Comparison")
plt.xlabel("Scenario Selection Method")
plt.ylabel("Average Scenario Diversity")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "experiment_03_scenario_diversity.png",
    dpi=300
)

plt.show()

# ============================================================
# GRAPH 4 - TOTAL COMPUTATIONAL TIME
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    df.groupby("method")["total_time_ms"].mean().reindex(methods),
    capsize=6
)

plt.title("Total Computational Time Comparison")
plt.xlabel("Scenario Selection Method")
plt.ylabel("Average Total Pipeline Time (ms)")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "experiment_03_total_pipeline_time.png",
    dpi=300
)

plt.show()


# ============================================================
# 6. GRAPH 4 - TOTAL PIPELINE COMPUTATIONAL TIME
# ============================================================

plt.figure(figsize=(9, 6))

plt.bar(
    summary.index,
    summary["total_time_ms"],
    yerr=df.groupby("method")[
        "total_time_ms"
    ].std().reindex(methods),
    capsize=6
)

plt.title("Total Pipeline Computational Time")
plt.xlabel("Scenario Selection Method")
plt.ylabel("Total Pipeline Time (ms)")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "experiment_03_total_pipeline_time.png",
    dpi=300
)

plt.show()

# ============================================================
# 7. COMPLETION
# ============================================================

print("\n====================================")
print("EXPERIMENT 03 VISUALIZATION COMPLETED")
print("====================================")

print(f"\nFigures saved in: {OUTPUT_DIR}")

for file in OUTPUT_DIR.glob("experiment_03_*.png"):
    print(file.name)
