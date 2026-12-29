#!/bin/bash
# Submit a PySpark application from src/ to the Spark Docker cluster.
# The application runs in the separate spark-app container, connected to the
# cluster over the shared Docker network (spark_network).
#
# Usage:  scripts/submit.sh <app.py> [application arguments...]
# Example:
#   scripts/submit.sh prepare_data.py --data-dir hdfs://namenode:9000/hms \
#       --output-dir hdfs://namenode:9000/hms/features --fraction 0.1
#
# Extra spark-submit options can be passed through SPARK_OPTS, e.g.
#   SPARK_OPTS="--executor-memory 1500m --total-executor-cores 2" scripts/submit.sh ...

APP="$1"; shift
docker exec spark-app /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --conf spark.driver.host=spark-app \
  $SPARK_OPTS \
  "/opt/app/$APP" "$@"
