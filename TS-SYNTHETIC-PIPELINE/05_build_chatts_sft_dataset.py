import json
import random

QA_PATH = "data/qa_dataset.jsonl"
TSEVOL_PATH = "data/tsevol_dataset.jsonl"
OUTPUT_PATH = "data/chatts_sft.jsonl"


# -----------------------------
# Load JSONL
# -----------------------------
def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


# -----------------------------
# Convert TS → ChatTS token format
# -----------------------------
def ts_to_token(ts):
    return "<ts><ts/>"


# -----------------------------
# Build ChatML sample
# -----------------------------
def build_chat_sample(item, source="qa"):
    
    ts = item["time_series"]
    attr = item.get("attributes", {})

    instruction = item.get("instruction", "Analyze the time series.")
    response = item.get("response", "")

    # If response is dict (QA format), flatten it
    if isinstance(response, dict):
        response = " | ".join([f"{k}: {v}" for k, v in response.items()])

    # ChatTS user prompt
    user_text = (
        f"I have a time series: {ts_to_token(ts)}\n"
        f"Task: {instruction}"
    )

    return {
        "messages": [
            {"role": "system", "content": "You are a time series reasoning assistant."},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": response}
        ],
        "timeseries": ts,   # IMPORTANT: keep raw signal
        "attributes": attr,
        "source": source
    }


# -----------------------------
# Merge datasets
# -----------------------------
def main():

    print("LOADING DATASETS...")

    qa_data = load_jsonl(QA_PATH)
    tsevol_data = load_jsonl(TSEVOL_PATH)

    print(f"QA samples: {len(qa_data)}")
    print(f"TSEvol samples: {len(tsevol_data)}")

    dataset = []

    print("CONVERTING QA...")
    for item in qa_data:
        dataset.append(build_chat_sample(item, source="qa"))

    print("CONVERTING TSEVOL...")
    for item in tsevol_data:
        dataset.append(build_chat_sample(item, source="tsevol"))

    print("SHUFFLING DATASET...")
    random.shuffle(dataset)

    print("SAVING CHATTS SFT DATASET...")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")

    print("DONE 🚀")
    print(f"TOTAL SAMPLES: {len(dataset)}")
    print(f"SAVED TO: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()