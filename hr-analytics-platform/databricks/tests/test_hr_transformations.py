"""
Unit tests for HR data transformations
Run with: pytest databricks/tests/test_hr_transformations.py
"""

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *


@pytest.fixture(scope="session")
def spark():
    """Create Spark session for testing"""
    return SparkSession.builder \
        .master("local[*]") \
        .appName("hr-analytics-tests") \
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
        .getOrCreate()


class TestDataQuality:
    """Test data quality transformations"""

    def test_null_handling(self, spark):
        """Test that null values are properly identified"""
        data = [
            ("EMP001", "John", "DEPT001"),
            ("EMP002", None, "DEPT001"),
            (None, "Jane", "DEPT002"),
        ]
        df = spark.createDataFrame(data, ["employee_id", "first_name", "department_id"])

        # Filter records with nulls in required fields
        valid = df.filter(
            col("employee_id").isNotNull() &
            col("department_id").isNotNull()
        )

        assert valid.count() == 2
        assert "EMP001" in [row.employee_id for row in valid.collect()]

    def test_deduplication(self, spark):
        """Test that deduplication keeps latest record"""
        from pyspark.sql.window import Window

        data = [
            ("EMP001", "2024-01-01 10:00:00", 100000),
            ("EMP001", "2024-01-01 12:00:00", 105000),  # Later timestamp - keep this
            ("EMP002", "2024-01-01 11:00:00", 80000),
        ]
        df = spark.createDataFrame(data, ["employee_id", "timestamp", "salary"])
        df = df.withColumn("timestamp", to_timestamp("timestamp"))

        window = Window.partitionBy("employee_id").orderBy(col("timestamp").desc())
        result = df \
            .withColumn("row_num", row_number().over(window)) \
            .filter(col("row_num") == 1) \
            .drop("row_num")

        assert result.count() == 2
        emp001 = result.filter(col("employee_id") == "EMP001").collect()[0]
        assert emp001.salary == 105000  # Latest value


class TestPIIMasking:
    """Test PII masking transformations"""

    def test_email_hashing(self, spark):
        """Test that email hashing produces consistent results"""
        data = [
            ("john@company.com",),
            ("john@company.com",),  # Same email
            ("jane@company.com",),
        ]
        df = spark.createDataFrame(data, ["email"])

        result = df.withColumn("email_hash", sha2(col("email"), 256))

        hashes = [row.email_hash for row in result.collect()]
        # Same email should produce same hash
        assert hashes[0] == hashes[1]
        # Different email should produce different hash
        assert hashes[0] != hashes[2]

    def test_email_domain_extraction(self, spark):
        """Test email domain extraction"""
        data = [
            ("john.smith@company.com",),
            ("jane.doe@subsidiary.company.com",),
            (None,),
        ]
        df = spark.createDataFrame(data, ["email"])

        result = df.withColumn(
            "email_domain",
            when(col("email").isNotNull(),
                 regexp_extract(col("email"), "@(.+)$", 1))
            .otherwise(None)
        )

        domains = [row.email_domain for row in result.collect()]
        assert domains[0] == "company.com"
        assert domains[1] == "subsidiary.company.com"
        assert domains[2] is None


class TestAgeBandCalculation:
    """Test age band calculations"""

    def test_age_band_assignment(self, spark):
        """Test correct age band assignment"""
        # Using fixed dates for testing
        data = [
            ("2000-01-01",),  # 24 years old -> Under 25
            ("1995-01-01",),  # 29 years old -> 25-34
            ("1985-01-01",),  # 39 years old -> 35-44
            ("1975-01-01",),  # 49 years old -> 45-54
            ("1965-01-01",),  # 59 years old -> 55+
        ]
        df = spark.createDataFrame(data, ["date_of_birth"])
        df = df.withColumn("date_of_birth", to_date("date_of_birth"))

        # Use a fixed reference date for testing
        reference_date = to_date(lit("2024-01-01"))

        result = df.withColumn(
            "age_band",
            when(year(reference_date) - year(col("date_of_birth")) < 25, "Under 25")
            .when(year(reference_date) - year(col("date_of_birth")) < 35, "25-34")
            .when(year(reference_date) - year(col("date_of_birth")) < 45, "35-44")
            .when(year(reference_date) - year(col("date_of_birth")) < 55, "45-54")
            .otherwise("55+")
        )

        bands = [row.age_band for row in result.collect()]
        assert bands[0] == "Under 25"
        assert bands[1] == "25-34"
        assert bands[2] == "35-44"
        assert bands[3] == "45-54"
        assert bands[4] == "55+"


class TestTenureCalculation:
    """Test tenure calculations"""

    def test_active_employee_tenure(self, spark):
        """Test tenure calculation for active employees"""
        data = [
            ("2024-01-01", None),  # Active employee
            ("2023-01-01", "2024-06-01"),  # Terminated employee
        ]
        df = spark.createDataFrame(data, ["hire_date", "termination_date"])
        df = df.withColumn("hire_date", to_date("hire_date"))
        df = df.withColumn("termination_date", to_date("termination_date"))

        # Use fixed current date for testing
        current = to_date(lit("2024-07-01"))

        result = df.withColumn(
            "tenure_months",
            months_between(
                coalesce(col("termination_date"), current),
                col("hire_date")
            ).cast("int")
        )

        tenures = [row.tenure_months for row in result.collect()]
        assert tenures[0] == 6  # Active: Jan to Jul
        assert tenures[1] == 5  # Terminated: Jan to Jun


class TestWorkforceMetrics:
    """Test workforce metrics calculations"""

    def test_headcount_by_department(self, spark):
        """Test headcount aggregation by department"""
        data = [
            ("EMP001", "DEPT001", True),
            ("EMP002", "DEPT001", True),
            ("EMP003", "DEPT001", False),  # Inactive
            ("EMP004", "DEPT002", True),
        ]
        df = spark.createDataFrame(data, ["employee_id", "department_id", "is_active"])

        result = df.groupBy("department_id").agg(
            count("*").alias("total_headcount"),
            sum(when(col("is_active"), 1).otherwise(0)).alias("active_headcount")
        )

        dept001 = result.filter(col("department_id") == "DEPT001").collect()[0]
        assert dept001.total_headcount == 3
        assert dept001.active_headcount == 2

    def test_turnover_rate_calculation(self, spark):
        """Test turnover rate calculation"""
        # Simplified test
        active_count = 100
        terminations = 5

        turnover_rate = (terminations / active_count) * 100

        assert turnover_rate == 5.0


class TestRiskScoring:
    """Test attrition risk scoring"""

    def test_risk_score_calculation(self, spark):
        """Test risk score calculation logic"""
        data = [
            (6, 2.5, 400),   # New hire, low rating, old review -> high risk
            (24, 4.0, 30),   # Normal tenure, good rating, recent review -> low risk
            (72, 3.5, 200),  # Long tenure, ok rating, old review -> medium risk
        ]
        df = spark.createDataFrame(data, ["tenure_months", "avg_rating", "days_since_review"])

        result = df.withColumn(
            "risk_score",
            when(col("tenure_months") < 12, 0.2).otherwise(0) +
            when(col("tenure_months") > 60, 0.1).otherwise(0) +
            when(col("avg_rating") < 3.0, 0.3).otherwise(0) +
            when(col("days_since_review") > 365, 0.2).otherwise(0)
        )

        scores = [row.risk_score for row in result.collect()]
        assert scores[0] == 0.7  # 0.2 + 0.3 + 0.2
        assert scores[1] == 0.0  # No risk factors
        assert scores[2] == 0.1  # Long tenure only


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
