"""
test_stream.py

Simple continuous test for the SKAB sensor stream.

This file:
    1. Imports SensorStream from data_stream.py
    2. Reads valve1/1.csv
    3. Displays every sensor sample
    4. Repeats the experiment when it reaches the end
    5. Runs until Ctrl+C is pressed

This file does NOT perform preprocessing or ML inference.
It is only a stream visualization/debug tool.
"""

from src.data_stream import SensorStream


# ============================================================
# CONFIGURATION
# ============================================================

CSV_FILE = "data/SKAB/valve1/1.csv"

# Set to True if you want one sample every real second.
#
# False = runs as fast as possible
# True  = approximately one sample per second
#
REALTIME = True

DELAY = 0.1


# ============================================================
# DISPLAY ONE SAMPLE
# ============================================================

def display_sample(sample, sample_number):
    """
    Display one sensor sample in the terminal.
    """

    print("\033[2J\033[H", end="")

    print("=" * 75)
    print("                 SKAB SENSOR STREAM")
    print("=" * 75)

    print(f"Sample number : {sample_number}")
    print(f"Timestamp     : {sample['timestamp']}")

    print("-" * 75)
    print("SENSOR DATA")
    print("-" * 75)

    sensors = sample["sensors"]

    print(
        f"Accelerometer1RMS      : "
        f"{sensors['Accelerometer1RMS']}"
    )

    print(
        f"Accelerometer2RMS      : "
        f"{sensors['Accelerometer2RMS']}"
    )

    print(
        f"Current                : "
        f"{sensors['Current']}"
    )

    print(
        f"Pressure               : "
        f"{sensors['Pressure']}"
    )

    print(
        f"Temperature            : "
        f"{sensors['Temperature']}"
    )

    print(
        f"Thermocouple           : "
        f"{sensors['Thermocouple']}"
    )

    print(
        f"Voltage                : "
        f"{sensors['Voltage']}"
    )

    print(
        f"Volume Flow RateRMS    : "
        f"{sensors['Volume Flow RateRMS']}"
    )

    print("-" * 75)
    print("GROUND TRUTH")
    print("-" * 75)

    print(
        f"Anomaly                : "
        f"{sample['anomaly']}"
    )

    print(
        f"Changepoint            : "
        f"{sample['changepoint']}"
    )

    print("-" * 75)

    print(
        "Streaming... "
        "Press Ctrl+C to stop."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("Starting SKAB continuous stream test...")
    print("=" * 75)

    print(f"Source: {CSV_FILE}")
    print(f"Realtime mode: {REALTIME}")
    print()
    print("Press Ctrl+C to stop.")
    print()

    try:

        sample_number = 0

        while True:

            # ------------------------------------------------
            # Create a new stream for the experiment
            # ------------------------------------------------

            stream = SensorStream(
                CSV_FILE,
                realtime=REALTIME,
                delay=DELAY,
            )


            # ------------------------------------------------
            # Consume the stream
            # ------------------------------------------------

            for sample in stream.stream():

                sample_number += 1

                display_sample(
                    sample,
                    sample_number
                )


    except KeyboardInterrupt:

        print("\n")
        print("=" * 75)
        print("STREAM STOPPED")
        print("=" * 75)

        print(
            f"Total samples displayed: "
            f"{sample_number}"
        )

        print("Exited by Ctrl+C.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()