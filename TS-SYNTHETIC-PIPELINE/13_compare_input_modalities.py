import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ======================================================
# PATHS
# ======================================================

BASE_DIR = Path(r"E:\Thesis\TS-SYNTHETIC-PIPELINE")
EVAL_DIR = BASE_DIR / "data" / "evaluation_csvs"

RESULTS_DIR = BASE_DIR / "results" / "input_modality_comparison"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ======================================================
# RESULT FILES
# ======================================================

RESULT_FILES = {
    "Gemini_Text_TimeSeries": EVAL_DIR / "gemini_results.csv",
    "OpenAI_Text_TimeSeries": EVAL_DIR / "openai_results.csv",
    "ChatTS_Raw_TimeSeries": EVAL_DIR / "pump_fault_predictions_complete.csv",
    "OpenAI_Image_TimeSeries": BASE_DIR / "results" / "image_based_experiment" / "tables" / "openai_image_based_results.csv",
    "Groq_Llama_Text_TimeSeries": EVAL_DIR / "groq_results.csv",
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


def load_result(path):
    df = pd.read_csv(path)

    if "file_name" in df.columns and "filename" not in df.columns:
        df = df.rename(columns={"file_name": "filename"})

    df["ground_truth"] = df["ground_truth"].apply(normalize_label)
    df["prediction"] = df["prediction"].apply(normalize_label)

    df = df[df["ground_truth"].isin(LABELS)]
    df = df[df["prediction"].isin(LABELS)]

    return df


def compute_metrics(df, method):
    y_true = df["ground_truth"]
    y_pred = df["prediction"]

    acc = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )

    overall = {
        "method": method,
        "samples": len(df),
        "accuracy": acc,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean()
    }

    per_class = pd.DataFrame({
        "method": method,
        "fault": LABELS,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })

    return overall, per_class


# ======================================================
# PLOTS
# ======================================================

def plot_accuracy(overall_df):
    plot_df = overall_df.copy()
    plot_df["accuracy_percent"] = plot_df["accuracy"] * 100
    plot_df = plot_df.sort_values("accuracy_percent")

    plt.figure(figsize=(10, 6))
    plt.barh(plot_df["method"], plot_df["accuracy_percent"])
    plt.xlabel("Accuracy (%)")
    plt.ylabel("Experiment / Input Modality")
    plt.title("Fault Diagnosis Accuracy by Input Modality")
    plt.xlim(0, 100)

    for i, v in enumerate(plot_df["accuracy_percent"]):
        plt.text(v + 1, i, f"{v:.1f}%", va="center")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "accuracy_by_input_modality.png", dpi=300)
    plt.close()


def plot_macro_f1(overall_df):
    plot_df = overall_df.copy()
    plot_df["macro_f1_percent"] = plot_df["macro_f1"] * 100
    plot_df = plot_df.sort_values("macro_f1_percent")

    plt.figure(figsize=(10, 6))
    plt.barh(plot_df["method"], plot_df["macro_f1_percent"])
    plt.xlabel("Macro F1 (%)")
    plt.ylabel("Experiment / Input Modality")
    plt.title("Macro F1 Score by Input Modality")
    plt.xlim(0, 100)

    for i, v in enumerate(plot_df["macro_f1_percent"]):
        plt.text(v + 1, i, f"{v:.1f}%", va="center")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "macro_f1_by_input_modality.png", dpi=300)
    plt.close()


def plot_text_vs_image(overall_df):
    selected = overall_df[
        overall_df["method"].isin([
            "OpenAI_Text_TimeSeries",
            "OpenAI_Image_TimeSeries"
        ])
    ].copy()

    selected["accuracy_percent"] = selected["accuracy"] * 100

    plt.figure(figsize=(7, 5))
    plt.bar(selected["method"], selected["accuracy_percent"])
    plt.ylabel("Accuracy (%)")
    plt.xlabel("OpenAI Input Type")
    plt.title("OpenAI Text-Based vs Image-Based Fault Diagnosis")
    plt.ylim(0, 100)
    plt.xticks(rotation=20, ha="right")

    for i, v in enumerate(selected["accuracy_percent"]):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "openai_text_vs_image_accuracy.png", dpi=300)
    plt.close()


def plot_per_class_f1(per_class_df):
    plt.figure(figsize=(11, 6))

    for method in per_class_df["method"].unique():
        temp = per_class_df[per_class_df["method"] == method]
        plt.plot(
            temp["fault"],
            temp["f1_score"],
            marker="o",
            label=method
        )

    plt.ylabel("F1 Score")
    plt.xlabel("Fault Class")
    plt.title("Per-Class F1 Score Across Input Modalities")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "per_class_f1_by_input_modality.png", dpi=300)
    plt.close()


# ======================================================
# MAIN
# ======================================================

def main():
    overall_rows = []
    per_class_tables = []

    print("Comparing input modalities...\n")

    for method, path in RESULT_FILES.items():
        if not path.exists():
            print(f"Skipping {method}: file not found -> {path}")
            continue

        print(f"Processing: {method}")

        df = load_result(path)
        overall, per_class = compute_metrics(df, method)

        overall_rows.append(overall)
        per_class_tables.append(per_class)

    overall_df = pd.DataFrame(overall_rows)
    per_class_df = pd.concat(per_class_tables, ignore_index=True)

    overall_df.to_csv(TABLES_DIR / "input_modality_overall_metrics.csv", index=False)
    per_class_df.to_csv(TABLES_DIR / "input_modality_per_class_metrics.csv", index=False)

    plot_accuracy(overall_df)
    plot_macro_f1(overall_df)
    plot_text_vs_image(overall_df)
    plot_per_class_f1(per_class_df)

    print("\nDONE 🚀")
    print(f"Tables saved to:  {TABLES_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")

    print("\nOverall comparison:")
    print(overall_df)


if __name__ == "__main__":
    main()