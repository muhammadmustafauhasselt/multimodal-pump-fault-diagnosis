import json
import random


INPUT_PATH = "data/pump_tsevol_dataset.jsonl"

OUTPUT_PATH = "data/pump_chatts_sft.jsonl"


def load_jsonl(path):

    data = []

    with open(path, "r") as f:

        for line in f:
            data.append(json.loads(line))

    return data


def main():

    dataset = load_jsonl(INPUT_PATH)

    final_dataset = []

    for sample in dataset:

        messages = [

            {
                "role": "system",
                "content": "You are an industrial pump monitoring assistant."
            },

            {
                "role": "user",
                "content":
                f"I have pump sensor readings: <ts><ts/>\n"
                f"Task: {sample['instruction']}"
            },

            {
                "role": "assistant",
                "content": sample["response"]
            }
        ]

        final_dataset.append({

            "messages": messages,

            "timeseries": [
                sample["sensors"]["temperature"],
                sample["sensors"]["vibration"],
                sample["sensors"]["pressure"],
                sample["sensors"]["flow_rate"],
                sample["sensors"]["current"],
                sample["sensors"]["rpm"]
            ],

            "fault": sample["fault"],

            "source": "pump_tsevol"
        })

    random.shuffle(final_dataset)

    with open(OUTPUT_PATH, "w") as f:

        for item in final_dataset:
            f.write(json.dumps(item) + "\n")

    print("Final Pump ChatTS SFT dataset built 🚀")


if __name__ == "__main__":
    main()