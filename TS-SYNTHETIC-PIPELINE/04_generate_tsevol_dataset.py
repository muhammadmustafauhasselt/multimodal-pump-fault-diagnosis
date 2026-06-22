import json
from tqdm import tqdm

from utils.tsevol_utils import evolve_sample

INPUT_PATH = "data/qa_dataset.jsonl"
OUTPUT_PATH = "data/tsevol_dataset.jsonl"

NUM_EVOLUTIONS_PER_SAMPLE = 3


def load_dataset(path):
    dataset = []
    
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                dataset.append(json.loads(line))
    
    return dataset


def save_dataset(dataset, path):
    with open(path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item) + "\n")


def main():

    print("LOADING QA DATASET...")

    dataset = load_dataset(INPUT_PATH)

    evolved_dataset = []

    print("GENERATING TSEVOL DATASET...")

    for sample in tqdm(dataset):

        evolved_samples = evolve_sample(
            sample,
            num_variants=NUM_EVOLUTIONS_PER_SAMPLE
        )

        evolved_dataset.extend(evolved_samples)

    save_dataset(evolved_dataset, OUTPUT_PATH)

    print("TSEVOL DATASET GENERATED SUCCESSFULLY 🚀")
    print(f"TOTAL SAMPLES: {len(evolved_dataset)}")
    print(f"SAVED TO: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()