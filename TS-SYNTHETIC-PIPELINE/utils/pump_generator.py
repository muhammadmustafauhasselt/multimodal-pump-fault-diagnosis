import numpy as np
import random

from config.pump_config import FAULT_TYPES
from utils.pump_faults import FAULT_SIGNATURES


SEQ_LEN = 256


def generate_base_signal(mean, noise=1.0):
    return np.random.normal(mean, noise, SEQ_LEN)


def apply_fault(signal, pattern):

    signal = signal.copy()

    if pattern == "increasing":
        signal += np.linspace(0, 20, SEQ_LEN)

    elif pattern == "slow_increase":
        signal += np.linspace(0, 5, SEQ_LEN)

    elif pattern == "rapid_increase":
        signal += np.linspace(0, 40, SEQ_LEN)

    elif pattern == "decreasing":
        signal -= np.linspace(0, 20, SEQ_LEN)

    elif pattern == "drop":
        signal -= np.linspace(0, 15, SEQ_LEN)

    elif pattern == "spikes":
        spike_idx = np.random.choice(SEQ_LEN, 15)

        for idx in spike_idx:
            signal[idx] += np.random.uniform(5, 10)

    elif pattern == "oscillating_drop":

        oscillation = np.sin(np.linspace(0, 20, SEQ_LEN)) * 5

        signal += oscillation
        signal -= np.linspace(0, 10, SEQ_LEN)

    return signal


def generate_pump_sample():

    fault = random.choice(FAULT_TYPES)

    sensors = {

        "temperature": generate_base_signal(60, 2),
        "vibration": generate_base_signal(1.5, 0.3),
        "pressure": generate_base_signal(50, 2),
        "flow_rate": generate_base_signal(100, 3),
        "current": generate_base_signal(10, 1),
        "rpm": generate_base_signal(3000, 20)
    }

    signature = FAULT_SIGNATURES[fault]

    for sensor, pattern in signature.items():

        sensors[sensor] = apply_fault(
            sensors[sensor],
            pattern
        )

    return {
        "sensors": {
            k: v.tolist()
            for k, v in sensors.items()
        },
        "fault": fault
    }