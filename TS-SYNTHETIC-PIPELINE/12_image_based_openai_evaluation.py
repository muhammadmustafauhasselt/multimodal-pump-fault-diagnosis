import os
import re
import json
import time
import base64
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from openai import OpenAI

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

# ======================================================
# CONFIG
# ======================================================

BASE_DIR = Path(r"E:\Thesis\TS-SYNTHETIC-PIPELINE")
EVAL_DIR = BASE_DIR / "data" / "evaluation_csvs"
MANIFEST_PATH = EVAL_DIR / "manifest.csv"

OUTPUT_DIR = BASE_DIR / "results" / "image_based_experiment"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_RESULTS = TABLES_DIR / "openai_image_based_results.csv"

MODEL = "gpt-4o"

# Set LIMIT = 5 for quick test first, then None for all 50
LIMIT = None

LABELS = [
    "normal",
    "bearing_wear",
    "cavitation",
    "overheating",
    "blockage",
]

SENSORS = [
    "temperature",
    "vibration",
    "pressure",
    "flow_rate",
    "current",
    "rpm",
]

API_KEY = ""

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. Run:\n"
        'setx OPENAI_API_KEY "your_key_here"\n'
        "Then close and reopen PowerShell."
    )

client = OpenAI(api_key=API_KEY)


# ======================================================
# LABEL NORMALIZATION
# ======================================================

def normalize_fault(label):
    label = str(label).lower().strip()
    label = label.replace("-", "_").replace(" ", "_")

    if "bearing" in label:
        return "bearing_wear"
    if "cavitation" in label:
        return "cavitation"
    if "overheat" in label:
        return "overheating"
    if "block" in label:
        return "blockage"
    if "normal" in label or "healthy" in label:
        return "normal"

    return "unknown"


# ======================================================
# IMAGE GENERATION
# ======================================================

def generate_multivariate_plot(csv_path, output_path, filename):
    df = pd.read_csv(csv_path)

    fig, axes = plt.subplots(
        nrows=7,
        ncols=1,
        figsize=(13, 16),
        sharex=True
    )

    fig.suptitle(
        f"Multivariate Centrifugal Pump Sensor Time Series\n{filename}",
        fontsize=16
    )

    # Normalized overlay
    ax = axes[0]

    for sensor in SENSORS:
        values = df[sensor].astype(float)
        min_v = values.min()
        max_v = values.max()

        if max_v - min_v == 0:
            normalized = values * 0
        else:
            normalized = (values - min_v) / (max_v - min_v)

        ax.plot(normalized, label=sensor, linewidth=1.4)

    ax.set_title("Normalized overlay of all sensors")
    ax.set_ylabel("Normalized value")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # Individual raw sensor plots without numeric annotations
    for i, sensor in enumerate(SENSORS, start=1):
        ax = axes[i]
        values = df[sensor].astype(float)

        ax.plot(values, linewidth=1.4)
        ax.set_title(sensor)
        ax.set_ylabel(sensor)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time step")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, dpi=200)
    plt.close()

# ======================================================
# IMAGE ENCODING
# ======================================================

def encode_image_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ======================================================
# PROMPT
# ======================================================

def build_prompt():
    return """
You are a centrifugal pump fault diagnosis expert.

You are given an image showing multivariate time-series plots from a centrifugal pump.

The image contains:
1. A normalized overlay of all sensors.
2. Raw time-series plots for:
   - temperature
   - vibration
   - pressure
   - flow_rate
   - current
   - rpm

Possible faults:

normal:
- all sensors stable

bearing_wear:
- temperature increasing
- vibration slowly increasing
- current slightly increasing

cavitation:
- pressure oscillating or dropping
- vibration spikes or strong fluctuations
- flow_rate decreasing

overheating:
- temperature rapidly increasing
- current increasing

blockage:
- flow_rate decreasing
- pressure dropping
- current increasing
- vibration is usually not the main symptom

Task:
Analyze the visual time-series patterns and predict exactly one pump condition.

Return ONLY valid JSON:

{
  "fault": "normal",
  "confidence": 0.0,
  "reasoning": "short explanation"
}

Rules:
- fault must be exactly one of: normal, bearing_wear, cavitation, overheating, blockage
- confidence must be between 0 and 1
- reasoning must be maximum 25 words
- do not include markdown
- do not include extra text
"""


# ======================================================
# OPENAI IMAGE CALL
# ======================================================

def call_openai_vision(image_path):
    image_b64 = encode_image_base64(image_path)

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": "You are an expert industrial pump fault diagnosis assistant."
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": build_prompt()
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        }
                    }
                ]
            }
        ]
    )

    return response.choices[0].message.content


# ======================================================
# RESPONSE PARSER
# ======================================================

def parse_response(text):
    if not text:
        return "unknown", 0, ""

    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            obj = json.loads(match.group())
            fault = normalize_fault(obj.get("fault", "unknown"))
            confidence = obj.get("confidence", 0)
            reasoning = obj.get("reasoning", "")
            return fault, confidence, reasoning
    except Exception:
        pass

    lowered = text.lower()

    if "bearing_wear" in lowered or "bearing wear" in lowered:
        return "bearing_wear", 0, text[:300]
    if "cavitation" in lowered:
        return "cavitation", 0, text[:300]
    if "overheating" in lowered or "overheat" in lowered:
        return "overheating", 0, text[:300]
    if "blockage" in lowered or "blocked" in lowered:
        return "blockage", 0, text[:300]
    if "normal" in lowered or "healthy" in lowered:
        return "normal", 0, text[:300]

    return "unknown", 0, text[:300]


# ======================================================
# METRICS + PLOTS
# ======================================================

def compute_and_save_metrics(results_df):
    y_true = results_df["ground_truth"]
    y_pred = results_df["prediction"]

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    )

    per_class_df = pd.DataFrame({
        "fault": LABELS,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support
    })

    overall_df = pd.DataFrame([{
        "model": "OpenAI_Image_Based",
        "samples": len(results_df),
        "accuracy": accuracy,
        "macro_precision": precision.mean(),
        "macro_recall": recall.mean(),
        "macro_f1": f1.mean()
    }])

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

    per_class_df.to_csv(TABLES_DIR / "image_based_per_class_metrics.csv", index=False)
    overall_df.to_csv(TABLES_DIR / "image_based_overall_metrics.csv", index=False)
    cm_df.to_csv(TABLES_DIR / "image_based_confusion_matrix.csv")

    with open(TABLES_DIR / "image_based_classification_report.txt", "w") as f:
        f.write(report)

    # Confusion matrix plot
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix - OpenAI Image-Based Fault Diagnosis")
    plt.colorbar()

    tick_marks = range(len(LABELS))
    plt.xticks(tick_marks, LABELS, rotation=45, ha="right")
    plt.yticks(tick_marks, LABELS)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.ylabel("Actual Fault")
    plt.xlabel("Predicted Fault")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "image_based_confusion_matrix.png", dpi=300)
    plt.close()

    # Per-class F1 plot
    plt.figure(figsize=(8, 5))
    plt.bar(per_class_df["fault"], per_class_df["f1_score"])
    plt.title("Per-Class F1 Score - Image-Based OpenAI Evaluation")
    plt.ylabel("F1 Score")
    plt.xlabel("Fault Class")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=25, ha="right")

    for i, v in enumerate(per_class_df["f1_score"]):
        plt.text(i, v + 0.02, f"{v:.2f}", ha="center")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "image_based_per_class_f1.png", dpi=300)
    plt.close()

    # Correct vs incorrect pie
    correct = int(results_df["correct"].sum())
    incorrect = int(len(results_df) - correct)

    plt.figure(figsize=(5, 5))
    plt.pie(
        [correct, incorrect],
        labels=["Correct", "Incorrect"],
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title("Correct vs Incorrect - Image-Based Evaluation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "image_based_correct_incorrect.png", dpi=300)
    plt.close()

    print("\nImage-based metrics:")
    print(overall_df)
    print("\nPer-class metrics:")
    print(per_class_df)


# ======================================================
# MAIN
# ======================================================

def main():
    manifest = pd.read_csv(MANIFEST_PATH)

    if LIMIT is not None:
        manifest = manifest.head(LIMIT)

    results = []

    print("Generating plots and running image-based OpenAI evaluation...\n")

    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
        filename = row["filename"]
        ground_truth = normalize_fault(row["ground_truth"])
        csv_path = BASE_DIR / row["relative_path"]

        image_name = filename.replace(".csv", ".png")
        image_path = PLOTS_DIR / image_name

        try:
            generate_multivariate_plot(
                csv_path=csv_path,
                output_path=image_path,
                filename=filename
            )

            raw_response = call_openai_vision(image_path)
            prediction, confidence, reasoning = parse_response(raw_response)

            correct = int(prediction == ground_truth)

            results.append({
                "filename": filename,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "correct": correct,
                "confidence": confidence,
                "reasoning": reasoning,
                "image_path": str(image_path),
                "raw_response": raw_response
            })

            print(
                f"{filename} | GT={ground_truth} | "
                f"PRED={prediction} | Correct={bool(correct)}"
            )

        except Exception as e:
            results.append({
                "filename": filename,
                "ground_truth": ground_truth,
                "prediction": "ERROR",
                "correct": 0,
                "confidence": 0,
                "reasoning": str(e),
                "image_path": str(image_path),
                "raw_response": str(e)
            })

            print(f"{filename} | ERROR: {e}")

        time.sleep(0.2)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_RESULTS, index=False, encoding="utf-8")

    compute_and_save_metrics(results_df)

    accuracy = results_df["correct"].mean() * 100

    print("\nDONE 🚀")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Results saved to: {OUTPUT_RESULTS}")
    print(f"Plots saved to:   {PLOTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Tables saved to:  {TABLES_DIR}")


if __name__ == "__main__":
    main()