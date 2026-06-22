import json
from huggingface_hub import InferenceClient
from tqdm import tqdm
from utils.output_parser import parse_output
from utils.validators import validate_response
from utils.prompt_builder import build_prompt
from utils.ts_generator import (
    detect_anomalies,
    filter_high_noise_anomalies,
    follows_trend,
    validate_indices,
    detect_seasonality
)
# ==========================================
# HUGGING FACE API CLIENT
# ==========================================

client = InferenceClient(
    model="Qwen/Qwen2.5-7B-Instruct",
    token=""
)

# ==========================================
# CALL QWEN API
# ==========================================

def call_qwen(prompt):

    response = client.chat_completion(
        messages=[
            {
                "role": "system",
                "content": "You are a synthetic dataset generator for time-series reasoning."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=300,
        temperature=0.7
    )

    return response.choices[0].message.content


# ==========================================
# GENERATE QA FROM TIME SERIES
# ==========================================

def generate_qa(ts_data):

    prompt = build_prompt(ts_data)

    try:

        output = call_qwen(prompt)

        parsed = parse_output(output)

        if parsed is None:

            return {
                "time_series": ts_data["series"],
                "attributes": ts_data["attributes"],
                "status": "invalid_json"
            }

        if not validate_response(parsed):

            return {
                "time_series": ts_data["series"],
                "attributes": ts_data["attributes"],
                "status": "failed_validation"
            }

        return {
            "time_series": ts_data["series"],
            "attributes": ts_data["attributes"],
            "instruction": parsed["instruction"],
            "response": parsed["response"],
            "status": "success"
        }

    except Exception as e:

        return {
            "time_series": ts_data["series"],
            "attributes": ts_data["attributes"],
            "status": f"ERROR: {str(e)}"
        }


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    input_file = "data/raw_timeseries.jsonl"
    output_file = "data/qa_dataset.jsonl"

    dataset = []

    # --------------------------------------
    # LOAD GENERATED TIME SERIES
    # --------------------------------------

    with open(input_file, "r") as f:

        for line in f:
            dataset.append(json.loads(line))

    qa_results = []

    # --------------------------------------
    # GENERATE QA PAIRS
    # --------------------------------------

    for ts_data in tqdm(dataset):

        result = generate_qa(ts_data)

        qa_results.append(result)

    # --------------------------------------
    # SAVE OUTPUT
    # --------------------------------------

    with open(output_file, "w") as f:

        for item in qa_results:
            f.write(json.dumps(item) + "\n")

    print("QA DATASET GENERATED SUCCESSFULLY 🚀")