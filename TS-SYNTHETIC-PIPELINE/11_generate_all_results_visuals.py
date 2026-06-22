import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

# ======================================================
# PATHS
# ======================================================

BASE_DIR = Path(r"E:\Thesis\TS-SYNTHETIC-PIPELINE")
EVAL_DIR = BASE_DIR / "data" / "evaluation_csvs"

RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ======================================================
# INPUT RESULT FILES
# ======================================================

RESULT_FILES = {
    "ChatTS_Knowledge": EVAL_DIR / "pump_fault_predictions_complete.csv",
    "Gemini": EVAL_DIR / "gemini_results.csv",
    "OpenAI_GPT": EVAL_DIR / "openai_results.csv",
    "Groq_Llama_3_3_70B": EVAL_DIR / "llama70b_results.csv",
}

LABELS = [
    "normal",
    "bearing_wear",
    "cavitation",
    "overheating",
    "blockage",
]


# ======================================================
# HELPERS
# ======================================================

def normalize_label(x):
    x = str(x).strip().lower()
    x = x.replace("-", "_").replace(" ", "_")

    if "bearing" in x:
        return "bearing_wear"
    if "cavitation" in x:
        return "cavitation"
    if "overheat" in x:
        return "overheating"
    if "block" in x:
        return "blockage"
    if "normal" in x:
        return "normal"

    return x


def load_result_file(path):
    df = pd.read_csv(path)

    # Handle slightly different column names
    if "file_name" in df.columns and "filename" not in df.columns:
        df = df.rename(columns={"file_name": "filename"})

    if "ground_truth" not in df.columns:
        raise ValueError(f"'ground_truth' column missing in {path}")

    if "prediction" not in df.columns:
        raise ValueError(f"'prediction' column missing in {path}")

    df["ground_truth"] = df["ground_truth"].apply(normalize_label)
    df["prediction"] = df["prediction"].apply(normalize_label)

    df = df[df["ground_truth"].isin(LABELS)]
    df = df[df["prediction"].isin(LABELS)]

    return df


def compute_metrics(df, model_name):
    y_true = df["ground_truth"]
    y_pred = df["prediction"]

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )

    per_class = pd.DataFrame({
        "model": model_name,
        "fault": LABELS,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })

    overall = {
        "model": model_name,
        "samples": len(df),
        "accuracy": accuracy,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean()
    }

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{x}" for x in LABELS],
        columns=[f"pred_{x}" for x in LABELS]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )

    return overall, per_class, cm_df, report


# ======================================================
# PLOTS
# ======================================================

def plot_accuracy_comparison(overall_df):
    plot_df = overall_df.copy()
    plot_df["accuracy_percent"] = plot_df["accuracy"] * 100

    plt.figure(figsize=(9, 5))
    plt.bar(plot_df["model"], plot_df["accuracy_percent"])
    plt.ylabel("Accuracy (%)")
    plt.xlabel("Model")
    plt.title("Model Accuracy Comparison")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, 100)

    for i, v in enumerate(plot_df["accuracy_percent"]):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_accuracy_comparison.png", dpi=300)
    plt.close()


def plot_per_class_f1(per_class_df):
    plt.figure(figsize=(10, 5))

    for model in per_class_df["model"].unique():
        temp = per_class_df[per_class_df["model"] == model]
        plt.plot(
            temp["fault"],
            temp["f1_score"],
            marker="o",
            label=model
        )

    plt.ylabel("F1 Score")
    plt.xlabel("Fault Class")
    plt.title("Per-Class F1 Score by Model")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "per_class_f1_scores.png", dpi=300)
    plt.close()


def plot_confusion_matrix(cm_df, model_name):
    matrix = cm_df.values

    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, interpolation="nearest")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.colorbar()

    tick_marks = range(len(LABELS))
    plt.xticks(tick_marks, LABELS, rotation=45, ha="right")
    plt.yticks(tick_marks, LABELS)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

    plt.ylabel("Actual Fault")
    plt.xlabel("Predicted Fault")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"confusion_matrix_{model_name}.png", dpi=300)
    plt.close()


def plot_correct_incorrect(df, model_name):
    correct = int((df["ground_truth"] == df["prediction"]).sum())
    incorrect = int(len(df) - correct)

    plt.figure(figsize=(5, 5))
    plt.pie(
        [correct, incorrect],
        labels=["Correct", "Incorrect"],
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title(f"Correct vs Incorrect - {model_name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"correct_incorrect_{model_name}.png", dpi=300)
    plt.close()


def plot_per_fault_accuracy(df, model_name):
    rows = []

    for fault in LABELS:
        temp = df[df["ground_truth"] == fault]
        if len(temp) == 0:
            acc = 0
        else:
            acc = (temp["ground_truth"] == temp["prediction"]).mean() * 100

        rows.append({
            "fault": fault,
            "accuracy": acc
        })

    plot_df = pd.DataFrame(rows)

    plt.figure(figsize=(8, 5))
    plt.bar(plot_df["fault"], plot_df["accuracy"])
    plt.ylabel("Accuracy (%)")
    plt.xlabel("Fault Class")
    plt.title(f"Per-Fault Accuracy - {model_name}")
    plt.ylim(0, 100)
    plt.xticks(rotation=25, ha="right")

    for i, v in enumerate(plot_df["accuracy"]):
        plt.text(i, v + 1, f"{v:.0f}%", ha="center")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"per_fault_accuracy_{model_name}.png", dpi=300)
    plt.close()


# ======================================================
# MAIN
# ======================================================

def main():
    all_overall = []
    all_per_class = []

    print("Generating result tables and visualizations...\n")

    for model_name, path in RESULT_FILES.items():

        if not path.exists():
            print(f"Skipping {model_name}: file not found -> {path}")
            continue

        print(f"Processing {model_name}")

        df = load_result_file(path)

        overall, per_class, cm_df, report = compute_metrics(df, model_name)

        all_overall.append(overall)
        all_per_class.append(per_class)

        # Save model-specific tables
        df.to_csv(TABLES_DIR / f"{model_name}_cleaned_predictions.csv", index=False)
        per_class.to_csv(TABLES_DIR / f"{model_name}_per_class_metrics.csv", index=False)
        cm_df.to_csv(TABLES_DIR / f"{model_name}_confusion_matrix.csv")

        with open(TABLES_DIR / f"{model_name}_classification_report.txt", "w") as f:
            f.write(report)

        # Save model-specific charts
        plot_confusion_matrix(cm_df, model_name)
        plot_correct_incorrect(df, model_name)
        plot_per_fault_accuracy(df, model_name)

    # Combined tables
    overall_df = pd.DataFrame(all_overall)
    per_class_df = pd.concat(all_per_class, ignore_index=True)

    overall_df.to_csv(TABLES_DIR / "overall_model_metrics.csv", index=False)
    per_class_df.to_csv(TABLES_DIR / "all_models_per_class_metrics.csv", index=False)

    # Combined charts
    plot_accuracy_comparison(overall_df)
    plot_per_class_f1(per_class_df)

    print("\nDONE 🚀")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Tables saved to:  {TABLES_DIR}")

    print("\nOverall Metrics:")
    print(overall_df)


if __name__ == "__main__":
    main()