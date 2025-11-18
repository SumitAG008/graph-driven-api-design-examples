# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze Layer - HR Data Ingestion
# MAGIC Ingest raw HR data from source systems into Bronze layer

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.types import *

# COMMAND ----------

# Widget for configuration
dbutils.widgets.text("storage_account", "hranalyticsdatalakedev", "Storage Account Name")
dbutils.widgets.text("catalog", "hr_catalog", "Catalog Name")

storage_account = dbutils.widgets.get("storage_account")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Employee Data Ingestion

# COMMAND ----------

# Define schema for employee data
employee_schema = StructType([
    StructField("employee_id", StringType(), False),
    StructField("first_name", StringType(), True),
    StructField("last_name", StringType(), True),
    StructField("email", StringType(), True),
    StructField("phone", StringType(), True),
    StructField("date_of_birth", StringType(), True),
    StructField("hire_date", StringType(), False),
    StructField("termination_date", StringType(), True),
    StructField("department_id", StringType(), False),
    StructField("job_code", StringType(), False),
    StructField("manager_id", StringType(), True),
    StructField("location_id", StringType(), True),
    StructField("employment_status", StringType(), False),
    StructField("employee_type", StringType(), False),
    StructField("salary", DoubleType(), True),
    StructField("gender", StringType(), True),
    StructField("ethnicity", StringType(), True)
])

# COMMAND ----------

# Read raw employee data
source_path = f"abfss://bronze@{storage_account}.dfs.core.windows.net/raw/employees/"

try:
    employee_df = spark.read \
        .format("json") \
        .schema(employee_schema) \
        .option("multiLine", True) \
        .load(source_path)

    # Add audit columns
    employee_df = employee_df \
        .withColumn("ingestion_timestamp", current_timestamp()) \
        .withColumn("source_file", input_file_name()) \
        .withColumn("processing_date", current_date())

    # Write to Bronze table
    bronze_table = f"{catalog}.bronze.employees_raw"

    employee_df.write \
        .format("delta") \
        .mode("append") \
        .option("mergeSchema", "true") \
        .saveAsTable(bronze_table)

    record_count = employee_df.count()
    print(f"Ingested {record_count} employee records to {bronze_table}")

except Exception as e:
    print(f"Error ingesting employee data: {str(e)}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## Performance Review Data Ingestion

# COMMAND ----------

# Define schema for performance reviews
performance_schema = StructType([
    StructField("review_id", StringType(), False),
    StructField("employee_id", StringType(), False),
    StructField("review_period", StringType(), False),
    StructField("manager_id", StringType(), True),
    StructField("rating", DoubleType(), True),
    StructField("goals_met", IntegerType(), True),
    StructField("review_date", StringType(), False)
])

# COMMAND ----------

# Read raw performance data
perf_source_path = f"abfss://bronze@{storage_account}.dfs.core.windows.net/raw/performance/"

try:
    perf_df = spark.read \
        .format("json") \
        .schema(performance_schema) \
        .option("multiLine", True) \
        .load(perf_source_path)

    # Add audit columns
    perf_df = perf_df \
        .withColumn("ingestion_timestamp", current_timestamp()) \
        .withColumn("source_file", input_file_name()) \
        .withColumn("processing_date", current_date())

    # Write to Bronze table
    perf_bronze_table = f"{catalog}.bronze.performance_raw"

    perf_df.write \
        .format("delta") \
        .mode("append") \
        .option("mergeSchema", "true") \
        .saveAsTable(perf_bronze_table)

    perf_count = perf_df.count()
    print(f"Ingested {perf_count} performance records to {perf_bronze_table}")

except Exception as e:
    print(f"Error ingesting performance data: {str(e)}")
    # Non-fatal - continue with other data

# COMMAND ----------

# MAGIC %md
# MAGIC ## Ingestion Summary

# COMMAND ----------

print("=" * 50)
print("Bronze Layer Ingestion Complete")
print("=" * 50)
print(f"Catalog: {catalog}")
print(f"Storage Account: {storage_account}")
print(f"Processing Date: {current_date()}")
