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
OUTPUT_PATH = EVAL_DIR / "gpt120b_results.csv"

GROQ_API_KEY = ""

#MODEL = "llama-3.3-70b-versatile"
MODEL = "openai/gpt-oss-120b"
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

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. Run:\n"
        'setx GROQ_API_KEY "your_groq_key_here"\n'
        "Then close and reopen PowerShell."
    )

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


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
        pct_change = (change / abs(start)) * 100 if abs(start) > 1e-9 else 0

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

Sensor statistics:
{summary}

Task:
Predict the most likely pump condition.

Important:
Choose exactly one fault from:
normal, bearing_wear, cavitation, overheating, blockage.

Return ONLY valid JSON in this exact format:

{{
  "fault": "normal",
  "confidence": 0,
  "reasoning": "short explanation"
}}
Return ONLY valid JSON in this exact format:

{
  "fault": "normal",
  "confidence": 0.0,
  "reasoning": "short"
}

Rules:
- fault must be exactly one of: normal, bearing_wear, cavitation, overheating, blockage
- confidence must be between 0 and 1
- reasoning must be maximum 20 words
- do not include markdown
- do not include extra text
"""


# ======================================================
# RESPONSE PARSING
# ======================================================

def parse_json_response(text):
    if not text:
        return {
            "fault": "unknown",
            "confidence": 0,
            "reasoning": ""
        }

    # Try full JSON first
    try:
        return json.loads(text)
    except Exception:
        pass

    # Try JSON block
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass

    # Fallback: extract fault manually even from broken JSON/text
    lowered = text.lower()

    if "bearing_wear" in lowered or "bearing wear" in lowered:
        fault = "bearing_wear"
    elif "cavitation" in lowered:
        fault = "cavitation"
    elif "overheating" in lowered or "overheat" in lowered:
        fault = "overheating"
    elif "blockage" in lowered or "blocked" in lowered:
        fault = "blockage"
    elif "normal" in lowered or "healthy" in lowered:
        fault = "normal"
    else:
        fault = "unknown"

    # Extract confidence if available
    conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', text)
    confidence = float(conf_match.group(1)) if conf_match else 0

    return {
        "fault": fault,
        "confidence": confidence,
        "reasoning": text[:300]
    }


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
# GROQ CALL
# ======================================================

def call_groq(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert industrial pump fault diagnosis assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0,
        max_tokens=512,
    )

    return response.choices[0].message.content


# ======================================================
# MAIN
# ======================================================

def main():
    manifest = pd.read_csv(MANIFEST_PATH)

    results = []

    for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
        filename = row["filename"]
        ground_truth = row["ground_truth"]

        csv_path = BASE_DIR / row["relative_path"]

        try:
            summary = summarize_csv(csv_path)
            prompt = build_prompt(summary)

            raw_response = call_groq(prompt)
            parsed = parse_json_response(raw_response)

            prediction = normalize_fault(parsed.get("fault", "unknown"))
            confidence = parsed.get("confidence", 0)
            reasoning = parsed.get("reasoning", "")

            correct = prediction == ground_truth

            results.append({
                "filename": filename,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "correct": int(correct),
                "confidence": confidence,
                "reasoning": reasoning,
                "raw_response": raw_response
            })

            print(f"{filename} | GT={ground_truth} | Pred={prediction} | Correct={correct}")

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

            print(f"{filename} | ERROR: {e}")

        time.sleep(0.2)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    accuracy = results_df["correct"].mean() * 100

    print("\n" + "=" * 50)
    print("GROQ RESULTS")
    print("=" * 50)
    print(f"Model: {MODEL}")
    print(f"Accuracy = {accuracy:.2f}%")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()