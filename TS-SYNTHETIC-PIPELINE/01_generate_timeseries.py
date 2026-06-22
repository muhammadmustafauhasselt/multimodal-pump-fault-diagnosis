import json
from utils.ts_generator import generate_time_series

NUM_SAMPLES = 10

output_file = "data/raw_timeseries.jsonl"

dataset = []

print("Generating synthetic time series...")

for _ in range(NUM_SAMPLES):

    ts = generate_time_series(length=100)

    dataset.append(ts)

with open(output_file, "w") as f:

    for item in dataset:
        f.write(json.dumps(item) + "\n")

print("Synthetic time series saved successfully 🚀")