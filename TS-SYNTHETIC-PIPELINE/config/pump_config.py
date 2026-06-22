PUMP_THRESHOLDS = {
    "temperature": {
        "normal": (40, 70),
        "warning": (70, 85),
        "critical": (85, 120)
    },

    "vibration": {
        "normal": (0, 2.8),
        "warning": (2.8, 4.5),
        "critical": (4.5, 10)
    },

    "pressure": {
        "normal": (45, 55),
        "warning": (35, 45),
        "critical": (0, 35)
    },

    "flow_rate": {
        "normal": (90, 110),
        "warning": (70, 90),
        "critical": (0, 70)
    },

    "current": {
        "normal": (8, 12),
        "warning": (12, 15),
        "critical": (15, 25)
    },

    "rpm": {
        "normal": (2950, 3050),
        "warning": (2800, 2950),
        "critical": (0, 2800)
    }
}


FAULT_TYPES = [
    "normal",
    "bearing_wear",
    "cavitation",
    "overheating",
    "blockage"
]