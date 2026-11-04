"""
data_stream.py

SKAB Sensor Data Stream Simulator
=================================

Reads SKAB CSV experiment files and streams sensor observations
sequentially to the preprocessing pipeline.

Each streamed sample contains:

    timestamp
    8 sensor values
    ground-truth anomaly label
    ground-truth changepoint label

IMPORTANT:
    - Only the 8 sensor values are ML input features.
    - anomaly and changepoint are ground-truth labels.
    - Labels are retained so the final pipeline can evaluate
      the Temp CNN predictions.

SKAB sensor channels:

    1. Accelerometer1RMS
    2. Accelerometer2RMS
    3. Current
    4. Pressure
    5. Temperature
    6. Thermocouple
    7. Voltage
    8. Volume Flow RateRMS

The official SKAB documentation calls the eighth signal
"RateRMS". The downloaded CSV files may contain the actual
column name "Volume Flow RateRMS", which is what this reader uses.

CSV format:
    SKAB files use semicolon-separated values (;).
"""

import time
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

# Root directory containing the SKAB dataset.
#
# Expected structure:
#
# data/
# └── SKAB/
#     ├── anomaly-free/
#     ├── valve1/
#     ├── valve2/
#     └── other/
#
SKAB_ROOT = Path("data/SKAB")


# ------------------------------------------------------------
# SENSOR CHANNELS
# ------------------------------------------------------------

SENSOR_COLUMNS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
]


# ------------------------------------------------------------
# GROUND-TRUTH LABELS
# ------------------------------------------------------------

LABEL_COLUMNS = [
    "anomaly",
    "changepoint",
]


# ------------------------------------------------------------
# ALL REQUIRED CSV COLUMNS
# ------------------------------------------------------------

REQUIRED_COLUMNS = [
    "datetime",
    *SENSOR_COLUMNS,
    *LABEL_COLUMNS,
]


# ============================================================
# SENSOR STREAM CLASS
# ============================================================

class SensorStream:
    """
    Simulates a live industrial sensor stream using one
    SKAB CSV experiment.

    The class validates the CSV header, then reads it in bounded
    chunks while exposing observations sequentially through the
    stream() generator.
    """

    def __init__(
        self,
        csv_path,
        realtime=False,
        delay=1.0,
    ):
        """
        Parameters
        ----------
        csv_path : str or Path
            Path to one SKAB CSV experiment.

        realtime : bool
            If True, wait between samples to simulate a
            real-time sensor stream.

        delay : float
            Delay in seconds between samples when realtime=True.
        """

        self.csv_path = Path(csv_path)

        self.realtime = realtime
        self.delay = delay

        if self.delay < 0:
            raise ValueError("delay must be non-negative.")

        # Load only schema/metadata up front. Samples are streamed
        # row-by-row from disk so the full experiment never needs
        # to live in memory.
        self._validate_header()
        self._row_count = None


    # ========================================================
    # LOAD CSV
    # ========================================================

    def _validate_header(self):
        """Validate file existence and required columns."""

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"SKAB file not found:\n"
                f"{self.csv_path}"
            )

        header = pd.read_csv(
            self.csv_path,
            sep=";",
            nrows=0,
        )

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column not in header.columns
        ]

        if missing_columns:

            print("\nColumns actually found in CSV:")
            print(header.columns.tolist())

            raise ValueError(
                "\nCSV is missing required SKAB columns:\n"
                + "\n".join(missing_columns)
            )

        return list(header.columns)


    def _count_rows(self) -> int:
        """Count valid rows without holding the file in memory."""

        return sum(len(chunk) for chunk in self._iter_chunks())


    def _iter_chunks(self):
        """Yield validated CSV chunks in chronological order."""

        for chunk in pd.read_csv(
            self.csv_path,
            sep=";",
            usecols=REQUIRED_COLUMNS,
            chunksize=10000,
        ):

            chunk["datetime"] = pd.to_datetime(
                chunk["datetime"],
                errors="coerce",
            )

            for column in SENSOR_COLUMNS:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce",
                )

            for column in LABEL_COLUMNS:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce",
                )

            chunk = chunk.dropna(
                subset=["datetime", *SENSOR_COLUMNS, *LABEL_COLUMNS]
            )

            if len(chunk) == 0:
                continue

            for column in LABEL_COLUMNS:
                if not chunk[column].isin([0, 1]).all():
                    raise ValueError(
                        f"Invalid {column} labels in {self.csv_path}."
                    )

                chunk[column] = chunk[column].astype(int)

            yield chunk.reset_index(drop=True)


    # ========================================================
    # STREAM DATA
    # ========================================================

    def stream(self):
        """
        Yield one sensor observation at a time.

        Each yielded sample has the following structure:

        {
            "timestamp": datetime,

            "sensors": {
                "Accelerometer1RMS": float,
                "Accelerometer2RMS": float,
                "Current": float,
                "Pressure": float,
                "Temperature": float,
                "Thermocouple": float,
                "Voltage": float,
                "Volume Flow RateRMS": float
            },

            "anomaly": int,
            "changepoint": int
        }

        The preprocessing pipeline should use only:

            sample["sensors"]

        for ML input.
        """

        previous_timestamp = None

        for chunk in self._iter_chunks():
            for _, row in chunk.iterrows():
                # ------------------------------------------------
                # Construct one sensor observation
                # ------------------------------------------------

                timestamp = row["datetime"]

                if (
                    previous_timestamp is not None
                    and timestamp < previous_timestamp
                ):
                    raise ValueError(
                        "CSV timestamps must be chronological: "
                        f"{timestamp} follows {previous_timestamp}."
                    )

                previous_timestamp = timestamp

                sample = {
                    "timestamp": timestamp,
                    "sensors": {
                        "Accelerometer1RMS": float(
                            row["Accelerometer1RMS"]
                        ),
                        "Accelerometer2RMS": float(
                            row["Accelerometer2RMS"]
                        ),
                        "Current": float(
                            row["Current"]
                        ),
                        "Pressure": float(
                            row["Pressure"]
                        ),
                        "Temperature": float(
                            row["Temperature"]
                        ),
                        "Thermocouple": float(
                            row["Thermocouple"]
                        ),
                        "Voltage": float(
                            row["Voltage"]
                        ),
                        "Volume Flow RateRMS": float(
                            row["Volume Flow RateRMS"]
                        ),
                    },
                    "anomaly": int(
                        row["anomaly"]
                    ),
                    "changepoint": int(
                        row["changepoint"]
                    ),
                }

                yield sample

                if self.realtime:
                    time.sleep(
                        self.delay
                    )


    # ========================================================
    # INFORMATION
    # ========================================================

    def __len__(self):
        """
        Return the number of valid samples in the experiment.
        """
        if self._row_count is None:
            self._row_count = self._count_rows()
        return self._row_count


    def get_sensor_names(self):
        """
        Return the ordered list of sensor channels.
        """

        return SENSOR_COLUMNS.copy()


# ============================================================
# FIND ALL SKAB CSV FILES
# ============================================================

def find_all_csv_files(
    root=SKAB_ROOT
):
    """
    Find every CSV experiment inside the SKAB directory.

    Returns
    -------
    list[Path]
        Sorted list of CSV files.
    """

    root = Path(root)


    # --------------------------------------------------------
    # Check root directory
    # --------------------------------------------------------

    if not root.exists():

        raise FileNotFoundError(
            f"SKAB directory not found:\n"
            f"{root}"
        )


    # --------------------------------------------------------
    # Search recursively
    # --------------------------------------------------------

    csv_files = sorted(
        root.rglob("*.csv")
    )


    # --------------------------------------------------------
    # Check result
    # --------------------------------------------------------

    if not csv_files:

        raise FileNotFoundError(
            f"No CSV files found inside:\n"
            f"{root}"
        )


    return csv_files


# ============================================================
# STREAM ALL EXPERIMENTS
# ============================================================

def stream_all_experiments(
    root=SKAB_ROOT,
    realtime=False,
    delay=1.0,
):
    """
    Stream every SKAB experiment sequentially.

    IMPORTANT:
        Each CSV remains a separate experiment.

    The function does NOT concatenate experiments into one
    artificial continuous time-series.
    """

    csv_files = find_all_csv_files(
        root
    )


    for csv_file in csv_files:

        print(
            f"\nStarting experiment:"
            f" {csv_file}"
        )


        stream = SensorStream(
            csv_file,
            realtime=realtime,
            delay=delay,
        )


        for sample in stream.stream():

            yield sample


# ============================================================
# DEBUG / TEST MODE
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # TEST ONE EXPERIMENT
    # --------------------------------------------------------

    test_file = (
        SKAB_ROOT
        / "valve1"
        / "1.csv"
    )


    # --------------------------------------------------------
    # Create stream
    # --------------------------------------------------------

    stream = SensorStream(
        test_file,
        realtime=False,
    )


    # --------------------------------------------------------
    # Display stream information
    # --------------------------------------------------------

    print(
        "=" * 60
    )

    print(
        "SKAB SENSOR STREAM"
    )

    print(
        "=" * 60
    )


    print(
        f"File: {test_file}"
    )

    print(
        f"Samples: {len(stream)}"
    )

    print(
        f"Sensors: "
        f"{len(stream.get_sensor_names())}"
    )


    # --------------------------------------------------------
    # Display sensor channels
    # --------------------------------------------------------

    print(
        "\nSensor channels:"
    )


    for sensor in stream.get_sensor_names():

        print(
            f"  - {sensor}"
        )


    # --------------------------------------------------------
    # Display first 5 streamed samples
    # --------------------------------------------------------

    print(
        "\nFirst 5 streamed samples:"
    )

    print(
        "-" * 60
    )


    for i, sample in enumerate(
        stream.stream()
    ):

        print(
            f"\nSample {i}"
        )


        print(
            f"Timestamp: "
            f"{sample['timestamp']}"
        )


        print(
            f"Sensors: "
            f"{sample['sensors']}"
        )


        print(
            f"Ground truth anomaly: "
            f"{sample['anomaly']}"
        )


        print(
            f"Ground truth changepoint: "
            f"{sample['changepoint']}"
        )


        # ----------------------------------------------------
        # Stop after five samples.
        #
        # This is ONLY for testing the stream.
        # It does NOT exist when preprocess.py consumes
        # the stream.
        # ----------------------------------------------------

        if i >= 4:

            break                                
