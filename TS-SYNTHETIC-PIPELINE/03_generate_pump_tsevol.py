import json
from tqdm import tqdm


INPUT_PATH = "data/pump_qa_dataset.jsonl"

OUTPUT_PATH = "data/pump_tsevol_dataset.jsonl"


EVOL_QUESTIONS = [

    "What maintenance action is recommended?",

    "What could happen if this condition continues?",

    "Which sensor indicates the strongest anomaly?",

    "Is immediate shutdown required?"
]


def load_jsonl(path):

    data = []

    with open(path, "r") as f:

        for line in f:
            data.append(json.loads(line))

    return data


def main():

    dataset = load_jsonl(INPUT_PATH)

    evolved_dataset = []

    for sample in tqdm(dataset):

        evolved_dataset.append(sample)

        for q in EVOL_QUESTIONS:

            new_sample = sample.copy()

            new_sample["instruction"] = q

            new_sample["response"] = (
                f"The observed sensor patterns indicate "
                f"{sample['fault'].replace('_', ' ')}."
            )

            evolved_dataset.append(new_sample)

    with open(OUTPUT_PATH, "w") as f:

        for item in evolved_dataset:
            f.write(json.dumps(item) + "\n")

    print("Pump TSEvol dataset generated 🚀")


if __name__ == "__main__":
    main()