from gradio_client import Client, handle_file
import pandas as pd
import os
import re
import time

# ==========================================
# CONFIG
# ==========================================

HF_TOKEN = ""

CHATTS_SPACE = "xiezhe22/ChatTS"

TEST_FOLDER = r"E:\Thesis\TS-SYNTHETIC-PIPELINE\data\chatts_test_csv"

OUTPUT_FILE = r"E:\Thesis\TS-SYNTHETIC-PIPELINE\data\chatts_validation_results.csv"

FAULT_FILES = {
    "normal.csv": "normal",
    "bearing_wear.csv": "bearing_wear",
    "cavitation.csv": "cavitation",
    "overheating.csv": "overheating",
    "blockage.csv": "blockage",
}

PROMPT = """
This data is from a centrifugal pump.

Sensors:
- temperature
- vibration
- pressure
- flow_rate
- current
- rpm

Known possible conditions:
- normal
- bearing_wear
- cavitation
- overheating
- blockage

Analyze the multivariate time series.

Return:
1. Key sensor patterns
2. Most likely condition
3. Reasoning
"""

# ==========================================
# CONNECT TO CHATTS
# ==========================================

client = Client(
    CHATTS_SPACE,
    hf_token=HF_TOKEN
)

results = []

# ==========================================
# TEST LOOP
# ==========================================

for filename, ground_truth in FAULT_FILES.items():

    csv_path = os.path.join(TEST_FOLDER, filename)

    print(f"\nTesting: {filename}")

    try:

        response = client.predict(
            prompt=PROMPT,
            csv_file=handle_file(csv_path),
            model_name="ChatTS-8B",
            api_name="/infer_chatts_stream"
        )

        response_lower = response.lower()

        prediction = "unknown"

        for fault in [
            "normal",
            "bearing_wear",
            "cavitation",
            "overheating",
            "blockage",
        ]:
            if fault in response_lower:
                prediction = fault
                break

        match = prediction == ground_truth

        print("Ground truth:", ground_truth)
        print("Prediction:  ", prediction)
        print("Match:       ", match)

        results.append({
            "file": filename,
            "ground_truth": ground_truth,
            "prediction": prediction,
            "match": match,
            "response": response
        })

        # avoid rate limiting
        time.sleep(5)

    except Exception as e:

        print(f"Error on {filename}: {e}")

        results.append({
            "file": filename,
            "ground_truth": ground_truth,
            "prediction": "ERROR",
            "match": False,
            "response": str(e)
        })

# ==========================================
# SAVE RESULTS
# ==========================================

pd.DataFrame(results).to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nValidation complete.")
print(f"Saved to: {OUTPUT_FILE}")