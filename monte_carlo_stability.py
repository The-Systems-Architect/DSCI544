# Purpose: Assess the stability of image-centroid spatial classifications by
# repeatedly comparing observed mean nearest-neighbor distances with Monte Carlo
# simulations of random patterns. Reports classification frequencies and p-values.
#
# Output files:
# - Monte Carlo classification stability10.csv: Per-image classification counts,
#   percentages, and p-value summaries, saved in the script's folder.

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import pandas as pd
import numpy as np
import os


# ============================================================
# SETTINGS
# ============================================================

# CSV should be in the same folder as this Python script
SCRIPT_FOLDER = Path(__file__).resolve().parent

CENTROID_FILE = SCRIPT_FOLDER / "ALL_IDB1_centroids.csv"

OUTPUT_FILE = (
    SCRIPT_FOLDER /
    "Monte Carlo classification stability.csv"
)

# Number of random CSR patterns used in EACH Monte Carlo test
NUMBER_OF_SIMULATIONS = 9999

# Number of times the complete Monte Carlo test is repeated
NUMBER_OF_REPETITIONS = 1000

ALPHA = 0.05

# Makes the experiment reproducible
BASE_SEED = 369

# Leave one logical processor available for Windows.
# On your 8-logical-processor computer this should normally use 7 workers.
CPU_COUNT = os.cpu_count() or 1
MAX_WORKERS = 12


# ============================================================
# REAL MEAN NEAREST-NEIGHBOR DISTANCE
# ============================================================

def mean_nearest_neighbor(points):

    differences = (
        points[:, np.newaxis, :]
        - points[np.newaxis, :, :]
    )

    squared_distances = np.sum(
        differences ** 2,
        axis=2
    ).astype(float)

    np.fill_diagonal(
        squared_distances,
        np.inf
    )

    nearest_distances = np.sqrt(
        squared_distances.min(axis=1)
    )

    return nearest_distances.mean()


# ============================================================
# GENERATE MANY RANDOM PATTERNS AT ONCE
# ============================================================

def simulate_mean_nn(
    rng,
    number_of_simulations,
    number_of_points,
    width_px,
    height_px
):

    # Generate X values for every simulation at once
    random_x = rng.integers(
        0,
        width_px,
        size=(
            number_of_simulations,
            number_of_points
        )
    )

    # Generate Y values for every simulation at once
    random_y = rng.integers(
        0,
        height_px,
        size=(
            number_of_simulations,
            number_of_points
        )
    )

    # Shape:
    # simulations x points x 2 coordinates
    random_points = np.stack(
        (random_x, random_y),
        axis=2
    )

    # Compare every point against every other point
    differences = (
        random_points[:, :, np.newaxis, :]
        - random_points[:, np.newaxis, :, :]
    )

    squared_distances = np.sum(
        differences ** 2,
        axis=3
    ).astype(float)

    # Prevent points from selecting themselves
    point_indices = np.arange(
        number_of_points
    )

    squared_distances[
        :,
        point_indices,
        point_indices
    ] = np.inf

    # Find nearest neighbor for every point
    nearest_distances = np.sqrt(
        squared_distances.min(axis=2)
    )

    # Mean nearest-neighbor distance for each simulation
    simulated_mean_nn = (
        nearest_distances.mean(axis=1)
    )

    return simulated_mean_nn


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def analyze_image(task):

    (
        image_number,
        observed_points,
        width_px,
        height_px,
        number_of_simulations,
        number_of_repetitions,
        alpha,
        base_seed
    ) = task

    number_of_points = len(
        observed_points
    )

    # Every image gets its own reproducible random stream
    seed = np.random.SeedSequence(
        [
            base_seed,
            int(image_number)
        ]
    )

    rng = np.random.default_rng(
        seed
    )

    # Real NN mean only needs to be calculated once
    observed_mean_nn = (
        mean_nearest_neighbor(
            observed_points
        )
    )

    # Classification counters
    clustered_count = 0
    dispersed_count = 0
    random_count = 0

    # Track p-values
    p_cluster_sum = 0.0
    p_dispersion_sum = 0.0

    min_p_cluster = 1.0
    max_p_cluster = 0.0

    min_p_dispersion = 1.0
    max_p_dispersion = 0.0


    # ========================================================
    # REPEAT COMPLETE MONTE CARLO EXPERIMENT
    # ========================================================

    for repetition in range(
        number_of_repetitions
    ):

        simulated_mean_nn = (
            simulate_mean_nn(
                rng=rng,

                number_of_simulations=
                    number_of_simulations,

                number_of_points=
                    number_of_points,

                width_px=width_px,

                height_px=height_px
            )
        )


        # ----------------------------------------------------
        # CLUSTERING P-VALUE
        # ----------------------------------------------------

        p_cluster = (
            np.count_nonzero(
                simulated_mean_nn
                <= observed_mean_nn
            ) + 1
        ) / (
            number_of_simulations + 1
        )


        # ----------------------------------------------------
        # DISPERSION P-VALUE
        # ----------------------------------------------------

        p_dispersion = (
            np.count_nonzero(
                simulated_mean_nn
                >= observed_mean_nn
            ) + 1
        ) / (
            number_of_simulations + 1
        )


        # Save p-value information
        p_cluster_sum += p_cluster
        p_dispersion_sum += p_dispersion

        min_p_cluster = min(
            min_p_cluster,
            p_cluster
        )

        max_p_cluster = max(
            max_p_cluster,
            p_cluster
        )

        min_p_dispersion = min(
            min_p_dispersion,
            p_dispersion
        )

        max_p_dispersion = max(
            max_p_dispersion,
            p_dispersion
        )


        # ----------------------------------------------------
        # CLASSIFICATION
        # ----------------------------------------------------

        if p_cluster < alpha:

            clustered_count += 1

        elif p_dispersion < alpha:

            dispersed_count += 1

        else:

            random_count += 1


    # ========================================================
    # FINAL RESULTS FOR THIS IMAGE
    # ========================================================

    clustered_percent = (
        clustered_count
        / number_of_repetitions
        * 100
    )

    dispersed_percent = (
        dispersed_count
        / number_of_repetitions
        * 100
    )

    random_percent = (
        random_count
        / number_of_repetitions
        * 100
    )


    classification_counts = {

        "clustered":
            clustered_count,

        "dispersed":
            dispersed_count,

        "consistent with random":
            random_count
    }


    most_common_classification = max(
        classification_counts,
        key=classification_counts.get
    )


    return {

        "image_number":
            int(image_number),

        "centroid_count":
            number_of_points,

        "observed_mean_nn":
            observed_mean_nn,

        "simulations_per_repetition":
            number_of_simulations,

        "classification_repetitions":
            number_of_repetitions,

        "clustered_count":
            clustered_count,

        "clustered_percent":
            clustered_percent,

        "dispersed_count":
            dispersed_count,

        "dispersed_percent":
            dispersed_percent,

        "consistent_with_random_count":
            random_count,

        "consistent_with_random_percent":
            random_percent,

        "most_common_classification":
            most_common_classification,

        "mean_p_cluster":
            p_cluster_sum
            / number_of_repetitions,

        "mean_p_dispersion":
            p_dispersion_sum
            / number_of_repetitions,

        "min_p_cluster":
            min_p_cluster,

        "max_p_cluster":
            max_p_cluster,

        "min_p_dispersion":
            min_p_dispersion,

        "max_p_dispersion":
            max_p_dispersion
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print(
        "Monte Carlo Classification Stability"
    )

    print(
        "=" * 45
    )

    print(
        f"Logical CPUs detected: {CPU_COUNT}"
    )

    print(
        f"Worker processes:      {MAX_WORKERS}"
    )

    print(
        f"Simulations/test:       "
        f"{NUMBER_OF_SIMULATIONS:,}"
    )

    print(
        f"Repeated tests/image:   "
        f"{NUMBER_OF_REPETITIONS:,}"
    )

    print()


    # --------------------------------------------------------
    # VERIFY INPUT FILE
    # --------------------------------------------------------

    if not CENTROID_FILE.exists():

        raise FileNotFoundError(
            "\nCould not find:\n"
            f"{CENTROID_FILE}\n\n"
            "Place ALL_IDB1_centroids.csv "
            "in the same folder as this script."
        )


    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    centroids = pd.read_csv(
        CENTROID_FILE
    )


    required_columns = [

        "image_number",
        "centroid_number",

        "x_px",
        "y_px",

        "width_px",
        "height_px"
    ]


    missing_columns = [

        column

        for column in required_columns

        if column
        not in centroids.columns
    ]


    if missing_columns:

        raise ValueError(
            "Missing required columns: "
            f"{missing_columns}"
        )


    # --------------------------------------------------------
    # BUILD IMAGE TASKS
    # --------------------------------------------------------

    tasks = []


    for image_number, group in centroids.groupby(
        "image_number"
    ):

        number_of_points = len(
            group
        )


        # NND cannot be calculated for one point
        if number_of_points < 2:

            print(
                f"Image "
                f"{int(image_number):03d}: "
                "skipped -- fewer than "
                "2 centroids"
            )

            continue


        width_px = int(
            group["width_px"].iloc[0]
        )

        height_px = int(
            group["height_px"].iloc[0]
        )


        observed_points = group[
            [
                "x_px",
                "y_px"
            ]
        ].to_numpy()


        tasks.append(

            (
                image_number,

                observed_points,

                width_px,
                height_px,

                NUMBER_OF_SIMULATIONS,
                NUMBER_OF_REPETITIONS,

                ALPHA,
                BASE_SEED
            )
        )


    print()

    print(
        f"Images to analyze: "
        f"{len(tasks)}"
    )

    print()

    print(
        "Starting parallel analysis..."
    )

    print()


    # --------------------------------------------------------
    # PARALLEL PROCESSING
    # --------------------------------------------------------

    results = []


    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:


        futures = {

            executor.submit(
                analyze_image,
                task
            ):
            task[0]

            for task in tasks
        }


        for future in as_completed(
            futures
        ):

            image_number = (
                futures[future]
            )

            try:

                result = future.result()

            except Exception as error:

                print(
                    f"Image "
                    f"{int(image_number):03d} "
                    f"FAILED: {error}"
                )

                continue


            results.append(
                result
            )


            print(

                f"Image "
                f"{int(image_number):03d} complete | "

                f"Clustered: "
                f"{result['clustered_count']:4d} | "

                f"Random: "
                f"{result['consistent_with_random_count']:4d} | "

                f"Dispersed: "
                f"{result['dispersed_count']:4d}"

            )


    # --------------------------------------------------------
    # CREATE FINAL DATAFRAME
    # --------------------------------------------------------

    stability = pd.DataFrame(
        results
    )


    stability = (
        stability
        .sort_values(
            "image_number"
        )
        .reset_index(
            drop=True
        )
    )


    # --------------------------------------------------------
    # SAVE LOCALLY
    # --------------------------------------------------------

    stability.to_csv(
        OUTPUT_FILE,
        index=False
    )


    print()

    print(
        "=" * 45
    )

    print(
        "Analysis complete."
    )

    print()

    print(
        "Results saved to:"
    )

    print(
        OUTPUT_FILE
    )

    print()

    print(
        stability.to_string(
            index=False
        )
    )


# ============================================================
# REQUIRED FOR WINDOWS MULTIPROCESSING
# ============================================================

if __name__ == "__main__":

    mp.freeze_support()

    main()