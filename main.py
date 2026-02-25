from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.window import Window
import os

spark = SparkSession.builder.appName("MusicAnalysis").getOrCreate()

# Load datasets
logs_df = spark.read.csv("listening_logs.csv", header=True, inferSchema=True)
metadata_df = spark.read.csv("songs_metadata.csv", header=True, inferSchema=True)
df = logs_df.join(metadata_df, on="song_id", how="left")

# Task 1: User Favorite Genres
print("--- Task 1: User Favorite Genres ---")
genre_duration_df = df.groupBy("user_id", "genre").agg(sum("duration_sec").alias("total_duration"))
window_spec = Window.partitionBy("user_id").orderBy(col("total_duration").desc())
favorite_genres_df = genre_duration_df.withColumn("rank", rank().over(window_spec)).filter(col("rank") == 1).drop("rank")
favorite_genres_df.show(10, truncate=False)

# Task 2: Average Listen Time
print("--- Task 2: Average Listen Time per User ---")
avg_listen_df = logs_df.groupBy("user_id").agg(avg("duration_sec").alias("avg_listen_time_sec"))
avg_listen_df.show(10, truncate=False)

# Task 3: Create your own Genre Loyalty Scores and rank them and list out top 10
print("--- Task 3: Top 10 Users by Genre Loyalty Score ---")
user_total_duration = df.groupBy("user_id").agg(sum("duration_sec").alias("total_user_duration"))
loyalty_df = genre_duration_df.join(user_total_duration, on="user_id") \
    .withColumn("loyalty_score", round((col("total_duration") / col("total_user_duration")) * 100, 2))
top_loyalty_df = loyalty_df.withColumn("loyalty_rank", rank().over(Window.partitionBy("user_id").orderBy(col("loyalty_score").desc()))) \
    .filter(col("loyalty_rank") == 1) \
    .orderBy(col("loyalty_score").desc())
top_loyalty_df.select("user_id", "genre", "loyalty_score").show(10, truncate=False)

# Task 4: Identify users who listen between 12 AM and 5 AM
print("--- Task 4: Users listening between 12 AM and 5 AM ---")
night_owls_df = logs_df.withColumn("hour", hour(col("timestamp"))) \
    .filter((col("hour") >= 0) & (col("hour") < 5)) \
    .select("user_id").distinct()
night_owls_df.show(10, truncate=False)

# Save outputs to file
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "output.txt")

with open(output_path, "w", encoding="utf-8") as f:
    f.write("--- Task 1: User Favorite Genres ---\n")
    f.write(favorite_genres_df.toPandas().to_string(index=False))
    f.write("\n\n--- Task 2: Average Listen Time per User ---\n")
    f.write(avg_listen_df.toPandas().to_string(index=False))
    f.write("\n\n--- Task 3: Top 10 Users by Genre Loyalty Score ---\n")
    f.write(top_loyalty_df.select("user_id", "genre", "loyalty_score").toPandas().to_string(index=False))
    f.write("\n\n--- Task 4: Users listening between 12 AM and 5 AM ---\n")
    f.write(night_owls_df.toPandas().to_string(index=False))
