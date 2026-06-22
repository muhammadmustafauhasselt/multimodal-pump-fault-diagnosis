import json

def build_prompt(ts_data):

    series = ts_data["series"]

    attributes = ts_data["attributes"]

    prompt = f"""
You are a time-series reasoning dataset generator.

Analyze the following time series.

Time Series:
{json.dumps(series)}

Known Characteristics:
- Trend: {attributes["trend"]}
- Shape: {attributes["shape"]}
- Noise Level: {attributes["noise_level"]}

Generate STRICT JSON only.

Required JSON format:

{{
    "instruction": "...",
    "response": "..."
}}

Rules:
1. Do NOT mention exact indices.
2. Do NOT invent values.
3. Explain patterns qualitatively.
4. Mention trend, seasonality, spikes, or anomalies only if visible.
5. Keep the response concise but analytical.
6. Output VALID JSON ONLY.
"""

    return prompt