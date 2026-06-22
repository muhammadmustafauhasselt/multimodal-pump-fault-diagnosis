import json
import csv
from pathlib import Path
from tqdm import tqdm

from utils.pump_generator import generate_pump_sample

OUTPUT_JSONL = "data/pump_raw_dataset.jsonl"
OUTPUT_CSV = "data/pump_raw_dataset.csv"
CHATTS_CSV_DIR = Path("data/chatts_test_csv")

NUM_SAMPLES = 1000

SENSOR_COLUMNS = [
    "temperature",
    "vibration",
    "pressure",
    "flow_rate",
    "current",
    "rpm"
]


def flatten_sample(sample, include_fault=True):
    sensors = sample["sensors"]
    length = len(next(iter(sensors.values())))

    rows = []

    for i in range(length):
        row = {
            sensor: sensors[sensor][i]
            for sensor in SENSOR_COLUMNS
        }

        if include_fault:
            row["fault"] = sample["fault"]

        rows.append(row)

    return rows


def save_one_chatts_csv(sample):
    """
    Saves one clean CSV per fault for ChatTS API/web demo.
    No fault column, only sensor columns.
    """
    CHATTS_CSV_DIR.mkdir(parents=True, exist_ok=True)

    fault = sample["fault"]
    output_path = CHATTS_CSV_DIR / f"{fault}.csv"

    # Do not overwrite if we already saved one example for this fault
    if output_path.exists():
        return

    rows = flatten_sample(sample, include_fault=False)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SENSOR_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    dataset = []
    full_csv_rows = []

    for _ in tqdm(range(NUM_SAMPLES)):
        sample = generate_pump_sample()
        dataset.append(sample)

        # Full CSV for your own dataset/evaluation
        full_csv_rows.extend(flatten_sample(sample, include_fault=True))

        # One clean sample CSV per fault for ChatTS
        save_one_chatts_csv(sample)

    # JSONL output
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")

    # Full CSV output
    fieldnames = SENSOR_COLUMNS + ["fault"]

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(full_csv_rows)

    print("Pump dataset generated successfully 🚀")
    print(f"JSONL: {OUTPUT_JSONL}")
    print(f"Full CSV: {OUTPUT_CSV}")
    print(f"ChatTS test CSV folder: {CHATTS_CSV_DIR}")


if __name__ == "__main__":
    main()