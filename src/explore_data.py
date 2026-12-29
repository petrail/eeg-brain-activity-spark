"""
Exploratory overview of the HMS - Harmful Brain Activity Classification dataset.

Prints the basic structure of the data: number of labeled segments, patients,
EEG recordings and spectrograms, class distribution, expert vote statistics,
and the schema of one EEG and one spectrogram Parquet file.

Usage (local):
    spark-submit src/explore_data.py --data-dir data
Usage (cluster, data on HDFS):
    spark-submit --master spark://spark-master:7077 src/explore_data.py \
        --data-dir hdfs://namenode:9000/hms
"""

import argparse

from pyspark.sql import SparkSession, functions as F

VOTE_COLS = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]


def parse_args():
    parser = argparse.ArgumentParser(description="Explore the HMS EEG dataset")
    parser.add_argument("--data-dir", default="data",
                        help="Folder with train.csv, train_eegs/ and train_spectrograms/ (local path or hdfs://...)")
    parser.add_argument("--agreement", type=float, default=0.8,
                        help="Expert agreement threshold (0-1) for counting high-confidence segments")
    return parser.parse_args()


def list_parquet_files(spark, path):
    """List .parquet files in a folder using the Hadoop FileSystem API (works for local paths and HDFS)."""
    jvm = spark._jvm
    hpath = jvm.org.apache.hadoop.fs.Path(path)
    fs = hpath.getFileSystem(spark._jsc.hadoopConfiguration())
    return [s.getPath().toString() for s in fs.listStatus(hpath) if s.getPath().getName().endswith(".parquet")]


def section(title):
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


def main():
    args = parse_args()
    spark = SparkSession.builder.appName("HMS - explore data").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.csv(f"{args.data_dir}/train.csv", header=True, inferSchema=True)
    df = df.withColumn("total_votes", sum(F.col(c) for c in VOTE_COLS))
    df = df.withColumn("agreement", F.greatest(*[F.col(c) for c in VOTE_COLS]) / F.col("total_votes"))
    df.cache()

    section("train.csv - schema")
    df.printSchema()

    section("Basic counts")
    total = df.count()
    print(f"Labeled segments (rows): {total}")
    print(f"Patients:                {df.select('patient_id').distinct().count()}")
    print(f"EEG recordings:          {df.select('eeg_id').distinct().count()}")
    print(f"Spectrograms:            {df.select('spectrogram_id').distinct().count()}")

    section("Missing values per column")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show(vertical=True)

    section("Class distribution (expert_consensus)")
    (df.groupBy("expert_consensus").count()
       .withColumn("percent", F.round(F.col("count") * 100 / total, 1))
       .orderBy(F.desc("count"))
       .show())

    section("Expert votes per segment")
    df.select(F.min("total_votes").alias("min"), F.max("total_votes").alias("max"),
              F.round(F.avg("total_votes"), 2).alias("avg")).show()

    section(f"Segments with expert agreement >= {args.agreement:.0%}")
    high = df.filter(F.col("agreement") >= args.agreement)
    print(f"{high.count()} of {total} segments")
    high.groupBy("expert_consensus").count().orderBy(F.desc("count")).show()

    section("Segments per patient")
    per_patient = df.groupBy("patient_id").count()
    per_patient.select(F.min("count").alias("min"), F.max("count").alias("max"),
                       F.round(F.avg("count"), 1).alias("avg")).show()

    section("Label offset in EEG recording (seconds)")
    df.select(F.min("eeg_label_offset_seconds").alias("min"),
              F.max("eeg_label_offset_seconds").alias("max")).show()

    for folder in ["train_eegs", "train_spectrograms"]:
        section(f"{folder}/")
        files = list_parquet_files(spark, f"{args.data_dir}/{folder}")
        print(f"Parquet files: {len(files)}")
        sample = spark.read.parquet(files[0])
        print(f"Example file: {files[0].split('/')[-1]}  ->  {sample.count()} rows x {len(sample.columns)} columns")
        print("Columns:", ", ".join(sample.columns[:25]) + (" ..." if len(sample.columns) > 25 else ""))

    spark.stop()


if __name__ == "__main__":
    main()
