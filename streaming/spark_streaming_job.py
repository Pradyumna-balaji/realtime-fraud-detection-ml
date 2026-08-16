"""
PySpark Structured Streaming job that consumes transactions from Kafka,
engineers features, and writes scored results (or to console for demo).
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *

def create_spark():
    return (
        SparkSession.builder
        .appName("FraudStreaming")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1")
        .getOrCreate()
    )

# Schema of incoming Kafka JSON
schema = StructType([
    StructField("transaction_id", StringType()),
    StructField("customer_id", StringType()),
    StructField("timestamp", StringType()),
    StructField("amount", DoubleType()),
    StructField("merchant_category", StringType()),
    StructField("distance_from_home", DoubleType()),
    StructField("previous_fraud_count", IntegerType()),
])

def main():
    spark = create_spark()
    spark.sparkContext.setLogLevel("WARN")

    # Read from Kafka
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "transactions")
        .option("startingOffsets", "latest")
        .load()
    )

    # Parse JSON
    parsed = (
        raw.select(F.from_json(F.col("value").cast("string"), schema).alias("data"))
        .select("data.*")
        .withColumn("event_time", F.to_timestamp("timestamp"))
    )

    # Feature engineering (Spark version)
    features = (
        parsed
        .withColumn("hour_of_day", F.hour("event_time"))
        .withColumn("day_of_week", F.dayofweek("event_time"))
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), 1).otherwise(0))
        .withColumn("is_night", F.when((F.col("hour_of_day") >= 22) | (F.col("hour_of_day") <= 5), 1).otherwise(0))
        .withColumn("log_amount", F.log1p("amount"))
        .withColumn("high_distance", F.when(F.col("distance_from_home") > 100, 1).otherwise(0))
        .withColumn(
            "merchant_risk",
            F.when(F.col("merchant_category") == "gambling", 0.45)
             .when(F.col("merchant_category") == "crypto", 0.50)
             .when(F.col("merchant_category") == "travel", 0.25)
             .otherwise(0.12)
        )
    )

    # For demo: write to console. In production → Kafka / DB / model serving
    query = (
        features.writeStream
        .outputMode("append")
        .format("console")
        .option("truncate", False)
        .start()
    )

    query.awaitTermination()

if __name__ == "__main__":
    main()
