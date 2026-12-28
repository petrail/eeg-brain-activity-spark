# eeg-brain-activity-spark

Detection of seizures and harmful brain activity in EEG signals using Apache Spark (HDFS, Spark SQL, MLlib)

**Project 1 – Big Data Processing and Analysis Systems**
Batch processing and analysis of large datasets using Apache Spark.

## Dataset
[HMS - Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification)
(Harvard Medical School, Kaggle) – EEG recordings of critically ill patients, 26.4 GB (Parquet + CSV),
1,950 patients, 106,800 segments labeled by medical experts (Seizure, LPD, GPD, LRDA, GRDA, Other).

The data is not included in this repository. Download it into `data/`:

    kaggle competitions download -c hms-harmful-brain-activity-classification -p data/

## Repository structure
| Folder | Contents |
|---|---|
| `src/` | Spark applications (batch analysis, ML training, prediction) and a standalone Python application |
| `scripts/` | Scripts for uploading data to HDFS and running the applications |
| `docker/` | Docker Compose setup for the Spark + HDFS cluster and its configuration |
| `data/` | Local data (not included in the repository) |
| `results/` | Analysis results and performance measurements |

## How to run
_(to be added)_

## Results
_(to be added)_
