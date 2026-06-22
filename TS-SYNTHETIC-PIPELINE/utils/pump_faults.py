FAULT_SIGNATURES = {

    "normal": {
        "temperature": "stable",
        "vibration": "stable",
        "pressure": "stable",
        "flow_rate": "stable",
        "current": "stable",
        "rpm": "stable"
    },

    "bearing_wear": {
        "temperature": "increasing",
        "vibration": "slow_increase",
        "current": "slight_increase"
    },

    "cavitation": {
        "pressure": "oscillating_drop",
        "vibration": "strong_spikes",
        "flow_rate": "unstable_decrease",
        "current": "slight_fluctuation",
        "rpm": "stable"
    },

    "overheating": {
        "temperature": "rapid_increase",
        "current": "increase"
    },

    "blockage": {
        "flow_rate": "steady_decrease",
        "pressure": "steady_drop",
        "current": "increase",
        "vibration": "stable",
        "rpm": "stable"
    }
}
