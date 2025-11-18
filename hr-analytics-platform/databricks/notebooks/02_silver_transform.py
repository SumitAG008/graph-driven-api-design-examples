# Databricks notebook source
# MAGIC %md
# MAGIC # Silver Layer - HR Data Transformation
# MAGIC Clean, validate, mask PII, and transform HR data

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.window import Window
from delta.tables import DeltaTable

# COMMAND ----------

# Configuration
dbutils.widgets.text("catalog", "hr_catalog", "Catalog Name")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Employee Data Transformation

# COMMAND ----------

# Read from Bronze
bronze_employees = spark.table(f"{catalog}.bronze.employees_raw")

print(f"Bronze records: {bronze_employees.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Data Quality Checks

# COMMAND ----------

# Check for nulls in required fields
print("Null check results:")
bronze_employees.select([
    count(when(col(c).isNull(), c)).alias(c)
    for c in ["employee_id", "hire_date", "department_id", "job_code"]
]).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Deduplication

# COMMAND ----------

# Remove duplicates - keep latest record per employee
window_spec = Window.partitionBy("employee_id").orderBy(col("ingestion_timestamp").desc())

deduped = bronze_employees \
    .withColumn("row_num", row_number().over(window_spec)) \
    .filter(col("row_num") == 1) \
    .drop("row_num")

print(f"After deduplication: {deduped.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### PII Masking & Transformation

# COMMAND ----------

# Transform and mask PII
silver_employees = deduped \
    .withColumn("hire_date", to_date(col("hire_date"), "yyyy-MM-dd")) \
    .withColumn("termination_date", to_date(col("termination_date"), "yyyy-MM-dd")) \
    .withColumn("date_of_birth", to_date(col("date_of_birth"), "yyyy-MM-dd")) \
    .withColumn("tenure_months",
        months_between(
            coalesce(col("termination_date"), current_date()),
            col("hire_date")
        ).cast("int")
    ) \
    .withColumn("is_active",
        col("termination_date").isNull() | (col("termination_date") > current_date())
    ) \
    .withColumn("age_band",
        when(year(current_date()) - year(col("date_of_birth")) < 25, "Under 25")
        .when(year(current_date()) - year(col("date_of_birth")) < 35, "25-34")
        .when(year(current_date()) - year(col("date_of_birth")) < 45, "35-44")
        .when(year(current_date()) - year(col("date_of_birth")) < 55, "45-54")
        .otherwise("55+")
    ) \
    .withColumn("first_name_masked", sha2(col("first_name"), 256)) \
    .withColumn("last_name_masked", sha2(col("last_name"), 256)) \
    .withColumn("email_hash", sha2(col("email"), 256)) \
    .withColumn("email_domain",
        when(col("email").isNotNull(),
            regexp_extract(col("email"), "@(.+)$", 1))
        .otherwise(None)
    ) \
    .drop("first_name", "last_name", "email", "phone", "date_of_birth")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Write to Silver with MERGE

# COMMAND ----------

silver_table = f"{catalog}.silver.employees"

# Prepare final columns
final_columns = [
    "employee_id", "first_name_masked", "last_name_masked",
    "email_hash", "email_domain", "hire_date", "termination_date",
    "tenure_months", "department_id", "job_code", "manager_id",
    "location_id", "employment_status", "employee_type", "salary",
    "gender", "ethnicity", "is_active", "age_band",
    "ingestion_timestamp", "processing_date"
]

silver_df = silver_employees.select(final_columns)

# Check if table exists and perform MERGE
if spark.catalog.tableExists(silver_table):
    delta_table = DeltaTable.forName(spark, silver_table)

    delta_table.alias("target").merge(
        silver_df.alias("source"),
        "target.employee_id = source.employee_id"
    ).whenMatchedUpdateAll() \
     .whenNotMatchedInsertAll() \
     .execute()

    print(f"Merged data into {silver_table}")
else:
    silver_df.write \
        .format("delta") \
        .mode("overwrite") \
        .saveAsTable(silver_table)

    print(f"Created {silver_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance Review Transformation

# COMMAND ----------

# Read performance data from bronze
try:
    bronze_perf = spark.table(f"{catalog}.bronze.performance_raw")

    # Deduplicate
    perf_window = Window.partitionBy("review_id").orderBy(col("ingestion_timestamp").desc())

    silver_perf = bronze_perf \
        .withColumn("row_num", row_number().over(perf_window)) \
        .filter(col("row_num") == 1) \
        .drop("row_num") \
        .withColumn("review_date", to_date(col("review_date"), "yyyy-MM-dd"))

    # Write to Silver
    perf_silver_table = f"{catalog}.silver.performance_reviews"

    if spark.catalog.tableExists(perf_silver_table):
        perf_delta = DeltaTable.forName(spark, perf_silver_table)
        perf_delta.alias("target").merge(
            silver_perf.alias("source"),
            "target.review_id = source.review_id"
        ).whenMatchedUpdateAll() \
         .whenNotMatchedInsertAll() \
         .execute()
    else:
        silver_perf.write \
            .format("delta") \
            .mode("overwrite") \
            .saveAsTable(perf_silver_table)

    print(f"Processed {silver_perf.count()} performance records")

except Exception as e:
    print(f"Performance data not available: {str(e)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("=" * 50)
print("Silver Layer Transformation Complete")
print("=" * 50)
display(spark.table(silver_table).limit(5))
