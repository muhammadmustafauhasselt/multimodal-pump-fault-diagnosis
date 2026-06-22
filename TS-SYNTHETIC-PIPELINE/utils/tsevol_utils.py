import random
import json


ANALYTICAL_TEMPLATES = [
    "Explain why this time series can still be classified as {trend}.",
    "Discuss whether the observed spikes affect the overall {trend} behavior.",
    "Analyze how the noise level influences interpretation of the series.",
    "Describe the relationship between the trend and fluctuations in the series.",
    "Explain how the shape characteristics support the identified trend."
]

COMPARATIVE_TEMPLATES = [
    "Compare the short-term fluctuations with the long-term behavior.",
    "Discuss whether temporary deviations change the overall interpretation.",
    "Analyze how local anomalies compare to the global trend.",
]

REASONING_TEMPLATES = [
    "Why is this series considered {trend} despite fluctuations?",
    "Explain the reasoning process behind identifying the shape as {shape}.",
    "How does the noise level affect confidence in the trend classification?",
]

ROBUSTNESS_TEMPLATES = [
    "Would the interpretation change if the noise level increased?",
    "Would removing spikes significantly alter the trend classification?",
    "How robust is the current classification against random fluctuations?",
]

ALL_TEMPLATE_GROUPS = [
    ANALYTICAL_TEMPLATES,
    COMPARATIVE_TEMPLATES,
    REASONING_TEMPLATES,
    ROBUSTNESS_TEMPLATES,
]


def generate_evolved_instruction(attributes):
    trend = attributes.get("trend", "stationary")
    shape = attributes.get("shape", "unknown")

    template_group = random.choice(ALL_TEMPLATE_GROUPS)
    template = random.choice(template_group)

    return template.format(
        trend=trend,
        shape=shape
    )


def generate_evolved_response(attributes):
    trend = attributes.get("trend", "stationary")
    shape = attributes.get("shape", "unknown")
    noise = attributes.get("noise_level", "medium")

    response = (
        f"The time series maintains an overall {trend} behavior "
        f"while exhibiting a {shape} structural pattern. "
        f"The {noise} noise level introduces variability, "
        f"but the dominant characteristics remain identifiable. "
        f"Temporary fluctuations or anomalies do not substantially "
        f"change the broader interpretation of the series."
    )

    return response


def evolve_sample(sample, num_variants=3):
    evolved_samples = []

    for _ in range(num_variants):

        evolved_instruction = generate_evolved_instruction(
            sample["attributes"]
        )

        evolved_response = generate_evolved_response(
            sample["attributes"]
        )

        evolved_sample = {
            "time_series": sample["time_series"],
            "attributes": sample["attributes"],
            "instruction": evolved_instruction,
            "response": evolved_response,
            "source": "tsevol"
        }

        evolved_samples.append(evolved_sample)

    return evolved_samples