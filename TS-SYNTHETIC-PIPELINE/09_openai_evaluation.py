import os
import re
import json
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from openai import OpenAI


# ======================================================
# CONFIG
# ======================================================

BASE_DIR = Path(r"E:\Thesis\TS-SYNTHETIC-PIPELINE")

EVAL_DIR = BASE_DIR / "data" / "evaluation_csvs"

MANIFEST_PATH = EVAL_DIR / "manifest.csv"

OUTPUT_PATH = EVAL_DIR / "openai_results.csv"

MODEL = "gpt-4.1"

LABELS = [
    "normal",
    "bearing_wear",
    "cavitation",
    "overheating",
    "blockage",
]


# ======================================================
# CLIENT
# ======================================================

API_KEY = ""

if not API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found.\n"
        'Run: setx OPENAI_API_KEY "your_key"'
    )

client = OpenAI(api_key=API_KEY)


# ======================================================
# CSV SUMMARY
# ======================================================

def summarize_csv(csv_path):

    df = pd.read_csv(csv_path)

    summary_lines = []

    for col in [
        "temperature",
        "vibration",
        "pressure",
        "flow_rate",
        "current",
        "rpm",
    ]:

        values = df[col].astype(float)

        start = values.iloc[0]
        end = values.iloc[-1]

        change = end - start

        pct_change = (
            change / abs(start) * 100
            if abs(start) > 1e-9
            else 0
        )

        summary_lines.append(
            f"{col}: "
            f"start={start:.3f}, "
            f"end={end:.3f}, "
            f"change={change:.3f}, "
            f"pct_change={pct_change:.2f}%, "
            f"min={values.min():.3f}, "
            f"max={values.max():.3f}, "
            f"mean={values.mean():.3f}, "
            f"std={values.std():.3f}"
        )

    return "\n".join(summary_lines)


# ======================================================
# PROMPT
# ======================================================

def build_prompt(summary):

    return f"""
You are a centrifugal pump fault diagnosis expert.

Possible faults:

- normal
- bearing_wear
- cavitation
- overheating
- blockage

Fault definitions:

normal:
all sensors stable

bearing_wear:
temperature increasing
vibration slowly increasing
current slightly increasing

cavitation:
pressure oscillating or dropping
vibration spikes
flow_rate decreasing

overheating:
temperature rapidly increasing
current increasing

blockage:
flow_rate decreasing
pressure dropping
current increasing

Sensor statistics:

{summary}

Return ONLY valid JSON:

{{
    "fault": "normal",
    "confidence": 0.0,
    "reasoning": "short explanation"
}}
"""


# ======================================================
# PARSER
# ======================================================

def normalize_fault(label):

    label = str(label).lower().strip()

    label = label.replace("-", "_")
    label = label.replace(" ", "_")

    if "bearing" in label:
        return "bearing_wear"

    if "cavitation" in label:
        return "cavitation"

    if "overheat" in label:
        return "overheating"

    if "block" in label:
        return "blockage"

    if "normal" in label:
        return "normal"

    return "unknown"


def parse_response(text):

    try:

        match = re.search(
            r"\{.*\}",
            text,
            re.DOTALL
        )

        if match:

            obj = json.loads(match.group())

            return (
                normalize_fault(obj.get("fault")),
                obj.get("confidence", 0),
                obj.get("reasoning", "")
            )

    except Exception:
        pass

    return "unknown", 0, text[:300]


# ======================================================
# OPENAI CALL
# ======================================================

def call_openai(prompt):

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert pump fault "
                    "diagnosis assistant."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


# ======================================================
# MAIN
# ======================================================

def main():

    manifest = pd.read_csv(MANIFEST_PATH)

    results = []

    for _, row in tqdm(
        manifest.iterrows(),
        total=len(manifest)
    ):

        filename = row["filename"]

        ground_truth = row["ground_truth"]

        csv_path = BASE_DIR / row["relative_path"]

        try:

            summary = summarize_csv(csv_path)

            prompt = build_prompt(summary)

            raw_response = call_openai(prompt)

            prediction, confidence, reasoning = (
                parse_response(raw_response)
            )

            correct = (
                prediction == ground_truth
            )

            results.append({
                "filename": filename,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "correct": int(correct),
                "confidence": confidence,
                "reasoning": reasoning,
                "raw_response": raw_response
            })

            print(
                f"{filename} | "
                f"GT={ground_truth} | "
                f"PRED={prediction} | "
                f"{correct}"
            )

        except Exception as e:

            results.append({
                "filename": filename,
                "ground_truth": ground_truth,
                "prediction": "ERROR",
                "correct": 0,
                "confidence": 0,
                "reasoning": str(e),
                "raw_response": str(e)
            })

            print(
                f"{filename} | ERROR: {e}"
            )

        time.sleep(0.2)

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    accuracy = (
        df["correct"].mean() * 100
    )

    print("\n====================")
    print("OPENAI RESULTS")
    print("====================")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()