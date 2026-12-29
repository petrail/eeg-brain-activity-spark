"""
Data preparation for the HMS EEG project.

Steps:
  1. Read train.csv (labeled segments) and derive labels:
       - total number of expert votes, expert agreement (share of the majority vote)
       - binary label is_seizure (1 = Seizure, 0 = any other class)
  2. Clean: drop duplicate labels and (optionally) segments with too few expert votes.
  3. Read the raw EEG recordings (one Parquet file per recording, 200 Hz, 20 channels)
     and compute per-channel features for every 50 s labeled segment:
       mean, standard deviation, minimum and maximum.
  4. Read the spectrograms (one Parquet file per recording, one row per 2 s,
     4 brain regions x 100 frequencies) and compute, for the 10-minute spectrogram
     window of every segment, the average log power in the delta, theta, alpha and
     beta frequency bands for each region.
  5. Save one row per segment (labels + features) as Parquet.

How the segment features are computed (fully in Spark, works on local files and HDFS):
  - every EEG row gets its recording id (from the file name) and its second in the
    recording (row index / 200)
  - rows are aggregated per (recording, second): count, sum, sum of squares, min, max
  - each segment is expanded to its 50 seconds and joined with these per-second values
  - per-second values are combined into segment mean, std, min and max
  Segments overlap, so aggregating per second first avoids reading the same rows many times.
  Spectrogram features are computed the same way: band power per spectrogram row first,
  then each segment's window of 300 rows (10 minutes) is joined and averaged.

Usage (local):
    spark-submit src/prepare_data.py --data-dir data --output-dir output/features
Usage (cluster, data on HDFS):
    spark-submit --master spark://spark-master:7077 src/prepare_data.py \
        --data-dir hdfs://namenode:9000/hms --output-dir hdfs://namenode:9000/hms/features
Only one kind of features:  --features eeg   or   --features spec
Smaller subset (e.g. 10% of the recordings, for development or scalability tests):
    spark-submit src/prepare_data.py --data-dir data --output-dir output/features_10 --fraction 0.1
"""

import argparse
import time

from pyspark.sql import SparkSession, functions as F

CHANNELS = ["Fp1", "F3", "C3", "P3", "F7", "T3", "T5", "O1", "Fz", "Cz", "Pz",
            "Fp2", "F4", "C4", "P4", "F8", "T4", "T6", "O2", "EKG"]
VOTE_COLS = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
SAMPLE_RATE = 200      # EEG samples per second
SEGMENT_SECONDS = 50   # length of one labeled EEG segment

REGIONS = ["LL", "RL", "LP", "RP"]   # left/right lateral, left/right parasagittal
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 20.0)}  # Hz
SPEC_WINDOW_SECONDS = 600   # spectrogram window of one segment (10 minutes)
SPEC_STEP_SECONDS = 2       # one spectrogram row per 2 seconds


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare labels and EEG features for the HMS dataset")
    parser.add_argument("--data-dir", default="data",
                        help="Folder with train.csv and train_eegs/ (local path or hdfs://...)")
    parser.add_argument("--output-dir", default="output/features",
                        help="Where to write the prepared segments (Parquet)")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="Fraction of EEG recordings to use (0-1), for development and scalability tests")
    parser.add_argument("--min-votes", type=int, default=1,
                        help="Drop segments with fewer expert votes than this")
    parser.add_argument("--max-missing", type=float, default=0.5,
                        help="Drop segments where more than this share of EEG values is missing")
    parser.add_argument("--features", choices=["eeg", "spec", "both"], default="both",
                        help="Which features to compute: EEG statistics, spectrogram band power, or both")
    parser.add_argument("--seed", type=int, default=42, help="Seed for choosing the --fraction subset")
    return parser.parse_args()


def load_labels(spark, args):
    df = spark.read.csv(f"{args.data_dir}/train.csv", header=True, inferSchema=True)
    rows_in = df.count()

    df = df.dropDuplicates(["label_id"])
    df = (df.withColumn("total_votes", sum(F.col(c) for c in VOTE_COLS))
            .withColumn("agreement", F.greatest(*[F.col(c) for c in VOTE_COLS]) / F.col("total_votes"))
            .withColumn("is_seizure", (F.col("expert_consensus") == "Seizure").cast("int"))
            .filter(F.col("total_votes") >= args.min_votes))

    if args.fraction < 1.0:
        # Deterministic selection of recordings by a hash of eeg_id: the same subset is chosen
        # every time (locally and on the cluster), and a smaller subset is always contained in
        # a larger one (10% inside 25% inside 50%), which keeps scalability tests comparable.
        # (DataFrame.sample() is not used: it can pick a different subset each time Spark
        # recomputes the DataFrame, e.g. with a different partitioning on the cluster.)
        bucket = F.abs(F.xxhash64(F.col("eeg_id"), F.lit(args.seed))) % 10000
        df = df.filter(bucket < int(args.fraction * 10000))

    print(f"Labeled segments: {rows_in} in train.csv, {df.count()} after cleaning/sampling")
    return df


def read_eeg(spark, data_dir, eeg_ids):
    """Read the selected EEG recordings with recording id and second for every row."""
    paths = [f"{data_dir}/train_eegs/{eeg_id}.parquet" for eeg_id in eeg_ids]
    eeg = spark.read.parquet(*paths).select(
        *CHANNELS,
        F.col("_metadata.file_name").alias("file_name"),
        F.col("_metadata.row_index").alias("row_index"),
    )
    eeg = (eeg.withColumn("eeg_id", F.regexp_extract("file_name", r"(\d+)\.parquet$", 1).cast("long"))
              .withColumn("second", (F.col("row_index") / SAMPLE_RATE).cast("int")))
    # NaN -> null, so that aggregations skip missing values; float32 -> double for precise sums
    for c in CHANNELS:
        eeg = eeg.withColumn(c, F.when(F.isnan(c), None).otherwise(F.col(c)).cast("double"))
    return eeg


def per_second_stats(eeg):
    aggs = []
    for c in CHANNELS:
        aggs += [F.count(c).alias(f"{c}_n"), F.sum(c).alias(f"{c}_s"), F.sum(F.col(c) * F.col(c)).alias(f"{c}_q"),
                 F.min(c).alias(f"{c}_min"), F.max(c).alias(f"{c}_max")]
    return eeg.groupBy("eeg_id", "second").agg(*aggs)


def segment_features(labels, seconds):
    segments = labels.select(
        "label_id", "eeg_id",
        F.explode(F.sequence(F.col("eeg_label_offset_seconds").cast("int"),
                             F.col("eeg_label_offset_seconds").cast("int") + SEGMENT_SECONDS - 1)).alias("second"))
    joined = segments.join(seconds, ["eeg_id", "second"])

    aggs = []
    for c in CHANNELS:
        aggs += [F.sum(f"{c}_n").alias(f"{c}_n"), F.sum(f"{c}_s").alias(f"{c}_s"), F.sum(f"{c}_q").alias(f"{c}_q"),
                 F.min(f"{c}_min").alias(f"{c}_min"), F.max(f"{c}_max").alias(f"{c}_max")]
    agg = joined.groupBy("label_id").agg(*aggs)

    features = [F.col("label_id")]
    for c in CHANNELS:
        n, s, q = F.col(f"{c}_n"), F.col(f"{c}_s"), F.col(f"{c}_q")
        features += [
            # try_divide: a channel with no values in the segment gives null instead of an error
            F.try_divide(s, n).alias(f"{c}_mean"),
            F.sqrt(F.greatest(F.try_divide(q - F.try_divide(s * s, n), n - 1), F.lit(0.0))).alias(f"{c}_std"),
            F.col(f"{c}_min"), F.col(f"{c}_max"),
        ]
    expected = SEGMENT_SECONDS * SAMPLE_RATE * len(CHANNELS)
    features.append((1 - sum(F.col(f"{c}_n") for c in CHANNELS) / expected).alias("missing_ratio"))
    return agg.select(*features)


def read_spectrograms(spark, data_dir, spectrogram_ids):
    """Read the selected spectrograms and compute log band power per row, region and band."""
    paths = [f"{data_dir}/train_spectrograms/{sid}.parquet" for sid in spectrogram_ids]
    spec = spark.read.parquet(*paths)

    band_cols = []
    for region in REGIONS:
        for band, (low, high) in BANDS.items():
            cols = [c for c in spec.columns
                    if c.startswith(region + "_") and low <= float(c.split("_")[1]) < high]
            # average power over the band's frequencies, skipping missing (NaN) values
            values = F.filter(F.array(*[F.col(f"`{c}`").cast("double") for c in cols]),  # backticks: names contain dots
                              lambda x: x.isNotNull() & ~F.isnan(x))
            # try_divide: a row where all values are missing gives null instead of a division-by-zero error
            mean_power = F.try_divide(F.aggregate(values, F.lit(0.0), lambda acc, x: acc + x), F.size(values))
            # log scale: spectrogram power spans several orders of magnitude
            band_cols.append(F.log1p(mean_power).alias(f"{region}_{band}"))

    return spec.select(
        F.regexp_extract(F.col("_metadata.file_name"), r"(\d+)\.parquet$", 1).cast("long").alias("spectrogram_id"),
        F.col("time").cast("int").alias("time"),
        *band_cols,
    )


def spectrogram_features(labels, spec_rows):
    # spectrogram rows are at odd seconds (1, 3, 5, ...): a window starting at offset t
    # covers rows t+1, t+3, ..., t+599
    offset = F.col("spectrogram_label_offset_seconds").cast("int")
    windows = labels.select(
        "label_id", "spectrogram_id",
        F.explode(F.sequence(offset + 1, offset + SPEC_WINDOW_SECONDS - 1, F.lit(SPEC_STEP_SECONDS))).alias("time"))
    feature_names = [f"{r}_{b}" for r in REGIONS for b in BANDS]
    return (windows.join(spec_rows, ["spectrogram_id", "time"])
                   .groupBy("label_id")
                   .agg(*[F.avg(c).alias(c) for c in feature_names]))


def main():
    args = parse_args()
    spark = (SparkSession.builder.appName("HMS - prepare data")
             # Large joins only through shuffle: Spark can misjudge a table as small and try to
             # broadcast it from the driver, which fails with the driver's limited memory.
             .config("spark.sql.autoBroadcastJoinThreshold", "-1")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    start = time.time()

    labels = load_labels(spark, args).cache()
    eeg_ids = [r.eeg_id for r in labels.select("eeg_id").distinct().collect()]
    print(f"EEG recordings to read: {len(eeg_ids)}")

    result = labels.select("label_id", "eeg_id", "eeg_sub_id", "eeg_label_offset_seconds",
                           "spectrogram_id", "spectrogram_label_offset_seconds", "patient_id",
                           "expert_consensus", *VOTE_COLS, "total_votes", "agreement", "is_seizure")

    if args.features in ("eeg", "both"):
        eeg = read_eeg(spark, args.data_dir, eeg_ids)
        result = (result.join(segment_features(labels, per_second_stats(eeg)), "label_id")
                        .filter(F.col("missing_ratio") <= args.max_missing))

    if args.features in ("spec", "both"):
        spectrogram_ids = [r.spectrogram_id for r in labels.select("spectrogram_id").distinct().collect()]
        print(f"Spectrograms to read: {len(spectrogram_ids)}")
        spec_rows = read_spectrograms(spark, args.data_dir, spectrogram_ids)
        result = result.join(spectrogram_features(labels, spec_rows), "label_id")

    # drop segments where a feature could not be computed (all values missing)
    result = result.dropna()

    result.write.mode("overwrite").parquet(args.output_dir)

    saved = spark.read.parquet(args.output_dir)
    print(f"Saved segments: {saved.count()}  ->  {args.output_dir}")
    n_eeg = len(CHANNELS) * 4 if args.features in ("eeg", "both") else 0
    n_spec = len(REGIONS) * len(BANDS) if args.features in ("spec", "both") else 0
    print(f"Columns: {len(saved.columns)} ({n_eeg} EEG features, {n_spec} spectrogram features)")
    saved.groupBy("is_seizure").count().orderBy("is_seizure").show()
    print(f"Elapsed time: {time.time() - start:.1f} s")
    spark.stop()


if __name__ == "__main__":
    main()
