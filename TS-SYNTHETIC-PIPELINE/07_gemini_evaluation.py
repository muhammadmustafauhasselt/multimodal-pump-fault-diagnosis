import os
import re
import json
import pandas as pd

from tqdm import tqdm
from google import genai


# =====================================
# CONFIG
# =====================================

API_KEY = ""

BASE_DIR = r"E:\Thesis\TS-SYNTHETIC-PIPELINE"

CSV_FOLDER = rf"{BASE_DIR}\data\evaluation_csvs"

MANIFEST = rf"{CSV_FOLDER}\manifest.csv"

OUTPUT_FILE = rf"{CSV_FOLDER}\gemini_results.csv"

MODEL = "gemini-2.5-flash"

# =====================================

client = genai.Client(api_key=API_KEY)


def build_prompt(df):

    summary = []

    for col in [
        "temperature",
        "vibration",
        "pressure",
        "flow_rate",
        "current",
        "rpm",
    ]:

        values = df[col]

        summary.append(
            f"""
Sensor: {col}

Start: {values.iloc[0]:.2f}
End: {values.iloc[-1]:.2f}
Mean: {values.mean():.2f}
Std: {values.std():.2f}
Min: {values.min():.2f}
Max: {values.max():.2f}
"""
        )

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

{''.join(summary)}

Return ONLY valid JSON:

{{
    "fault": "...",
    "confidence": 0,
    "reasoning": "..."
}}
"""

def extract_fault(response_text):

    try:
        match = re.search(r"\{.*\}", response_text, re.DOTALL)

        if match:
            obj = json.loads(match.group())

            return (
                obj.get("fault", "unknown"),
                obj.get("confidence", 0),
                obj.get("reasoning", "")
            )

    except:
        pass

    return "unknown", 0, response_text


manifest = pd.read_csv(MANIFEST)

results = []

for _, row in tqdm(manifest.iterrows(), total=len(manifest)):

    file_name = row["filename"]
    ground_truth = row["ground_truth"]

    csv_path = os.path.join(BASE_DIR, row["relative_path"])

    df = pd.read_csv(csv_path)

    prompt = build_prompt(df)

    try:

        response = client.models.generate_content(
            model=MODEL,
            contents=prompt
        )

        fault, confidence, reasoning = extract_fault(
            response.text
        )

    except Exception as e:

        fault = "ERROR"
        confidence = 0
        reasoning = str(e)

    correct = (
        fault.lower().strip()
        ==
        ground_truth.lower().strip()
    )

    results.append(
        {
            "file_name": file_name,
            "ground_truth": ground_truth,
            "prediction": fault,
            "confidence": confidence,
            "correct": correct,
            "reasoning": reasoning,
        }
    )

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

accuracy = results_df["correct"].mean() * 100

print()
print("=" * 50)
print("RESULTS")
print("=" * 50)

print(f"Accuracy = {accuracy:.2f}%")

print(f"Saved to:")
print(OUTPUT_FILE)