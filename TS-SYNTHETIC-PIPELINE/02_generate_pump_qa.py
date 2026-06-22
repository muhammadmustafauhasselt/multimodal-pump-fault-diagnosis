import json
import random

from tqdm import tqdm

from utils.pump_qa_templates import QA_TEMPLATES


INPUT_PATH = "data/pump_raw_dataset.jsonl"

OUTPUT_PATH = "data/pump_qa_dataset.jsonl"


def load_jsonl(path):

    data = []

    with open(path, "r") as f:

        for line in f:
            data.append(json.loads(line))

    return data


def main():

    dataset = load_jsonl(INPUT_PATH)

    qa_dataset = []

    for sample in tqdm(dataset):

        fault = sample["fault"]

        question = random.choice(
            QA_TEMPLATES[fault]
        )

        answer = f"The pump shows characteristics of {fault.replace('_', ' ')}."

        qa_dataset.append({

            "sensors": sample["sensors"],
            "fault": fault,
            "instruction": question,
            "response": answer
        })

    with open(OUTPUT_PATH, "w") as f:

        for item in qa_dataset:
            f.write(json.dumps(item) + "\n")

    print("Pump QA dataset generated 🚀")


if __name__ == "__main__":
    main()