# Databricks notebook source
# MAGIC %md
# MAGIC # Gold Layer - HR Analytics
# MAGIC Create business-ready aggregations and metrics

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.window import Window

# COMMAND ----------

# Configuration
dbutils.widgets.text("catalog", "hr_catalog", "Catalog Name")
catalog = dbutils.widgets.get("catalog")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Workforce Metrics

# COMMAND ----------

# Read from Silver
employees = spark.table(f"{catalog}.silver.employees")

# Calculate workforce metrics by department
workforce_metrics = employees \
    .groupBy("department_id") \
    .agg(
        count("*").alias("total_headcount"),
        sum(when(col("is_active"), 1).otherwise(0)).alias("active_headcount"),
        sum(when(col("employee_type") == "FTE", 1).otherwise(0)).alias("fte_count"),
        sum(when(col("employee_type") == "CONTRACTOR", 1).otherwise(0)).alias("contractor_count"),
        avg("tenure_months").alias("avg_tenure_months"),
        sum(when(col("hire_date") >= date_sub(current_date(), 30), 1).otherwise(0)).alias("new_hires_30d"),
        sum(when(
            (col("termination_date") >= date_sub(current_date(), 30)) &
            (col("termination_date") <= current_date()), 1
        ).otherwise(0)).alias("terminations_30d")
    ) \
    .withColumn("turnover_rate_30d",
        col("terminations_30d") / col("active_headcount") * 100
    ) \
    .withColumn("metric_date", current_date())

# Write to Gold
workforce_metrics.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(f"{catalog}.gold.workforce_metrics")

print("Workforce metrics created")
display(workforce_metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Diversity Metrics

# COMMAND ----------

# Calculate diversity metrics (aggregated - no individual PII)
diversity_metrics = employees \
    .filter(col("is_active") == True) \
    .groupBy("department_id") \
    .agg(
        count("*").alias("headcount"),
        # Gender distribution
        sum(when(col("gender") == "Male", 1).otherwise(0)).alias("male_count"),
        sum(when(col("gender") == "Female", 1).otherwise(0)).alias("female_count"),
        sum(when(col("gender").isin(["Non-Binary", "Other"]), 1).otherwise(0)).alias("other_gender_count"),
        # Age distribution
        sum(when(col("age_band") == "Under 25", 1).otherwise(0)).alias("under_25"),
        sum(when(col("age_band") == "25-34", 1).otherwise(0)).alias("age_25_34"),
        sum(when(col("age_band") == "35-44", 1).otherwise(0)).alias("age_35_44"),
        sum(when(col("age_band") == "45-54", 1).otherwise(0)).alias("age_45_54"),
        sum(when(col("age_band") == "55+", 1).otherwise(0)).alias("age_55_plus")
    ) \
    .withColumn("gender_diversity_index",
        # Simple diversity index: 1 - sum of squared proportions
        lit(1) - (
            pow(col("male_count") / col("headcount"), 2) +
            pow(col("female_count") / col("headcount"), 2) +
            pow(col("other_gender_count") / col("headcount"), 2)
        )
    ) \
    .withColumn("metric_date", current_date())

# Write to Gold
diversity_metrics.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(f"{catalog}.gold.diversity_metrics")

print("Diversity metrics created")
display(diversity_metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Compensation Analytics (Aggregated)

# COMMAND ----------

# Calculate compensation bands by job code (no individual salaries)
comp_analytics = employees \
    .filter(col("is_active") == True) \
    .filter(col("salary").isNotNull()) \
    .groupBy("job_code", "location_id") \
    .agg(
        count("*").alias("headcount"),
        min("salary").alias("min_salary"),
        expr("percentile_approx(salary, 0.25)").alias("p25_salary"),
        expr("percentile_approx(salary, 0.5)").alias("median_salary"),
        expr("percentile_approx(salary, 0.75)").alias("p75_salary"),
        max("salary").alias("max_salary"),
        avg("salary").alias("avg_salary"),
        stddev("salary").alias("stddev_salary")
    ) \
    .filter(col("headcount") >= 5)  # Only show where we have enough data

# Write to Gold
comp_analytics.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(f"{catalog}.gold.compensation_bands")

print("Compensation bands created")
display(comp_analytics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Attrition Risk Indicators

# COMMAND ----------

# Calculate risk indicators (requires performance data)
try:
    perf_reviews = spark.table(f"{catalog}.silver.performance_reviews")

    # Aggregate performance by employee
    perf_summary = perf_reviews \
        .groupBy("employee_id") \
        .agg(
            avg("rating").alias("avg_rating"),
            count("review_id").alias("review_count"),
            max("review_date").alias("last_review_date")
        )

    # Join with employees and calculate risk factors
    risk_indicators = employees \
        .filter(col("is_active") == True) \
        .join(perf_summary, "employee_id", "left") \
        .withColumn("days_since_review",
            datediff(current_date(), col("last_review_date"))
        ) \
        .withColumn("risk_score",
            # Simple risk scoring
            when(col("tenure_months") < 12, 0.2).otherwise(0) +
            when(col("tenure_months") > 60, 0.1).otherwise(0) +  # Long tenure, may be looking
            when(col("avg_rating") < 3.0, 0.3).otherwise(0) +
            when(col("days_since_review") > 365, 0.2).otherwise(0)
        ) \
        .select(
            "employee_id", "department_id", "tenure_months",
            "avg_rating", "days_since_review", "risk_score"
        )

    # Write to Gold
    risk_indicators.write \
        .format("delta") \
        .mode("overwrite") \
        .saveAsTable(f"{catalog}.gold.attrition_risk")

    print("Attrition risk indicators created")

except Exception as e:
    print(f"Could not calculate attrition risk: {str(e)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary Statistics

# COMMAND ----------

print("=" * 50)
print("Gold Layer Analytics Complete")
print("=" * 50)

# Summary
total_employees = employees.count()
active_employees = employees.filter(col("is_active") == True).count()
departments = employees.select("department_id").distinct().count()

print(f"Total Employees: {total_employees}")
print(f"Active Employees: {active_employees}")
print(f"Departments: {departments}")
print(f"Processing Date: {current_date()}")
