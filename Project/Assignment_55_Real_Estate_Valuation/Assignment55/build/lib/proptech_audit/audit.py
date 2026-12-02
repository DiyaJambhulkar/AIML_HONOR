"""PySpark data-quality audit (Unit V). Spark is imported lazily."""


def spark_audit(spark, parquet_path, bounds=(21.05, 21.25, 78.98, 79.20)):
    """Read a Parquet file with Spark and return a dict of quality metrics."""
    from pyspark.sql import functions as F

    la0, la1, lo0, lo1 = bounds
    sdf = spark.read.parquet(parquet_path)
    n = sdf.count()
    out_of_bounds = sdf.filter(~(F.col("lat").between(la0, la1)
                                 & F.col("lon").between(lo0, lo1))).count()
    nulls = sdf.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
                        for c in sdf.columns]).first().asDict()
    by_hood = {r["neighborhood"]: round(r["avg_price"], 0)
               for r in sdf.groupBy("neighborhood")
               .agg(F.avg("price").alias("avg_price")).collect()}
    return {"rows": n, "out_of_bounds": out_of_bounds,
            "null_counts": {k: int(v or 0) for k, v in nulls.items()},
            "avg_price_by_neighborhood": by_hood}


def spark_etl(spark, in_path, out_path):
    """Spark ETL: read Parquet -> clean/derive columns -> write Parquet partitioned by neighbourhood."""
    from pyspark.sql import functions as F

    sdf = spark.read.parquet(in_path)
    clean = (sdf.filter(F.col("price") > 0)
             .dropna(subset=["sqft", "price", "lat", "lon"])
             .withColumn("price_lakh", F.round(F.col("price") / 1e5, 2))
             .withColumn("size_band", F.when(F.col("sqft") < 1200, "small")
                         .when(F.col("sqft") < 2500, "medium").otherwise("large")))
    clean.write.mode("overwrite").partitionBy("neighborhood").parquet(out_path)
    return {"rows_in": sdf.count(), "rows_out": clean.count()}
