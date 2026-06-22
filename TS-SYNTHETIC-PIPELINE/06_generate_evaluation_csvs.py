import csv
import json
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm

from utils.pump_generator import generate_pump_sample


# ======================================================
# CONFIG
# ======================================================

OUTPUT_DIR = Path("data/evaluation_csvs")
MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"
RAW_JSONL_PATH = OUTPUT_DIR / "evaluation_raw_samples.jsonl"

SAMPLES_PER_FAULT = 10

FAULTS = [
    "normal",
    "bearing_wear",
    "cavitation",
    "overheating",
    "blockage",
]

SENSOR_COLUMNS = [
    "temperature",
    "vibration",
    "pressure",
    "flow_rate",
    "current",
    "rpm",
]


# ======================================================
# SAVE ONE SAMPLE AS CSV
# ======================================================

def save_sample_csv(sample, output_path):
    sensors = sample["sensors"]

    length = len(next(iter(sensors.values())))

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SENSOR_COLUMNS)
        writer.writeheader()

        for i in range(length):
            row = {
                sensor: sensors[sensor][i]
                for sensor in SENSOR_COLUMNS
            }
            writer.writerow(row)


# ======================================================
# MAIN
# ======================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = defaultdict(int)
    manifest_rows = []
    raw_samples = []

    total_needed = SAMPLES_PER_FAULT * len(FAULTS)

    print("Generating evaluation CSV files...")
    print(f"Target: {SAMPLES_PER_FAULT} samples per fault")
    print(f"Total target samples: {total_needed}")

    pbar = tqdm(total=total_needed)

    while sum(counts.values()) < total_needed:

        sample = generate_pump_sample()
        fault = sample["fault"]

        if fault not in FAULTS:
            continue

        if counts[fault] >= SAMPLES_PER_FAULT:
            continue

        counts[fault] += 1
        sample_id = counts[fault]

        fault_dir = OUTPUT_DIR / fault
        fault_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{fault}_{sample_id:03d}.csv"
        csv_path = fault_dir / filename

        save_sample_csv(sample, csv_path)

        manifest_rows.append({
            "filename": filename,
            "relative_path": str(csv_path).replace("\\", "/"),
            "ground_truth": fault
        })

        raw_samples.append({
            "filename": filename,
            "ground_truth": fault,
            "sample": sample
        })

        pbar.update(1)

    pbar.close()

    # Save manifest
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "relative_path", "ground_truth"]
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Save raw JSONL backup
    with open(RAW_JSONL_PATH, "w", encoding="utf-8") as f:
        for item in raw_samples:
            f.write(json.dumps(item) + "\n")

    print("\nDONE 🚀")
    print(f"CSV folder: {OUTPUT_DIR}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Raw backup: {RAW_JSONL_PATH}")
    print("\nGenerated counts:")

    for fault in FAULTS:
        print(f"{fault}: {counts[fault]}")


if __name__ == "__main__":
    main()