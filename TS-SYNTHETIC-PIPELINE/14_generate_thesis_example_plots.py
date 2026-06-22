from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Change these paths according to your local project structure
# ------------------------------------------------------------
DATA_ROOT = Path(r"E:\Thesis\TS-SYNTHETIC-PIPELINE\data\evaluation_csvs")
OUTPUT_DIR = Path(r"E:\Thesis\TS-SYNTHETIC-PIPELINE\results\thesis_figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Expected class names and output figure names
# ------------------------------------------------------------
FAULT_CLASSES = {
    "normal": "normal_example.png",
    "bearing_wear": "bearing_wear_example.png",
    "cavitation": "cavitation_example.png",
    "overheating": "overheating_example.png",
    "blockage": "blockage_example.png",
}


# ------------------------------------------------------------
# Sensor names and labels used in the thesis plots
# ------------------------------------------------------------
SENSOR_CONFIG = {
    "temperature": "Temperature ($^\\circ$C)",
    "vibration": "Vibration (mm/s RMS)",
    "pressure": "Pressure (bar)",
    "flow_rate": "Flow Rate (L/min)",
    "current": "Current (A)",
    "rpm": "Rotational Speed (RPM)",
}


# ------------------------------------------------------------
# Helper: standardize column names
# ------------------------------------------------------------
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df


# ------------------------------------------------------------
# Helper: find a representative CSV for each class
# ------------------------------------------------------------
def find_example_file(class_name: str) -> Path:
    candidates = list(DATA_ROOT.rglob(f"*{class_name}*.csv"))

    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found for class '{class_name}' inside {DATA_ROOT}"
        )

    # Pick the first file alphabetically for reproducibility
    return sorted(candidates)[0]


# ------------------------------------------------------------
# Plot one sample as six stacked time-series panels
# ------------------------------------------------------------
def plot_sample(csv_path: Path, class_name: str, output_path: Path) -> None:
    df = pd.read_csv(csv_path)
    df = standardize_columns(df)

    # Use explicit time column if available; otherwise use index
    if "time" in df.columns:
        x = df["time"]
        x_label = "Time"
    elif "timestamp" in df.columns:
        x = df["timestamp"]
        x_label = "Time"
    else:
        x = range(len(df))
        x_label = "Time step"

    available_sensors = [col for col in SENSOR_CONFIG.keys() if col in df.columns]

    if not available_sensors:
        raise ValueError(
            f"No expected sensor columns found in {csv_path}. "
            f"Available columns are: {list(df.columns)}"
        )

    fig, axes = plt.subplots(
        nrows=len(available_sensors),
        ncols=1,
        figsize=(12, 9),
        sharex=True
    )

    if len(available_sensors) == 1:
        axes = [axes]

    for ax, sensor in zip(axes, available_sensors):
        ax.plot(x, df[sensor], linewidth=1.8)
        ax.set_ylabel(SENSOR_CONFIG[sensor], fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel(x_label, fontsize=11)

    readable_title = class_name.replace("_", " ").title()
    fig.suptitle(
        f"Representative Sensor Readings: {readable_title}",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


# ------------------------------------------------------------
# Generate all five thesis figures
# ------------------------------------------------------------
for class_name, output_name in FAULT_CLASSES.items():
    csv_file = find_example_file(class_name)
    output_file = OUTPUT_DIR / output_name

    print(f"Using {csv_file.name} for class '{class_name}'")
    plot_sample(csv_file, class_name, output_file)


print("\nDone. Upload the PNG files from this folder to Overleaf:")
print(OUTPUT_DIR)