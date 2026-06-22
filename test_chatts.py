from gradio_client import Client, handle_file
from pathlib import Path

# ==========================================
# CONFIG
# ==========================================

CHATTS_SPACE = "xiezhe22/ChatTS"
MODEL_NAME = "ChatTS-8B"

CSV_PATH = Path(
    r"E:\Thesis\TS-SYNTHETIC-PIPELINE\data\chatts_test_csv\cavitation.csv"
)

# ==========================================
# SAFETY CHECK
# ==========================================

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

# ==========================================
# CHATTS CLIENT
# ==========================================

client = Client(CHATTS_SPACE)

# ==========================================
# PROMPT
# ==========================================

prompt = """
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
- bearing wear
- cavitation
- overheating
- blockage

The uploaded CSV contains only sensor readings. The true fault label is hidden.

Analyze the uploaded multivariate time series.

Identify:
1. Important sensor patterns
2. Most likely pump condition
3. Reasoning behind the diagnosis
4. Confidence level
"""

# ==========================================
# CHATTS API CALL
# ==========================================

result = client.predict(
    prompt=prompt,
    csv_file=handle_file(str(CSV_PATH)),
    model_name=MODEL_NAME,
    api_name="/infer_chatts_stream"
)

print("\n========== CHATTS RESULT ==========\n")
print(result)