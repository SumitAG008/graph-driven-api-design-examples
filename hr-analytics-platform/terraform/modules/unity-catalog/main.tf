# Unity Catalog Module for HR Analytics Platform
# Creates Metastore, Catalog, Schemas, and Access Controls

terraform {
  required_providers {
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.0"
    }
  }
}

# Create Unity Catalog Metastore
resource "databricks_metastore" "this" {
  name          = "${var.project_name}-metastore-${var.region}"
  storage_root  = "abfss://${var.unity_container_name}@${var.unity_storage_account_name}.dfs.core.windows.net/"
  owner         = var.metastore_admin_group
  region        = var.region
  force_destroy = var.force_destroy
}

# Assign metastore to workspace
resource "databricks_metastore_assignment" "this" {
  metastore_id = databricks_metastore.this.id
  workspace_id = var.databricks_workspace_id
}

# Create Storage Credential
resource "databricks_storage_credential" "external" {
  name = "${var.project_name}-storage-credential"

  azure_managed_identity {
    access_connector_id = var.access_connector_id
  }

  comment    = "Storage credential for HR data lake access"
  depends_on = [databricks_metastore_assignment.this]
}

# Create External Location for Bronze
resource "databricks_external_location" "bronze" {
  name            = "bronze"
  url             = "abfss://bronze@${var.datalake_storage_account_name}.dfs.core.windows.net/"
  credential_name = databricks_storage_credential.external.name
  comment         = "Bronze layer - raw HR data with PII"

  depends_on = [databricks_metastore_assignment.this]
}

# Create External Location for Silver
resource "databricks_external_location" "silver" {
  name            = "silver"
  url             = "abfss://silver@${var.datalake_storage_account_name}.dfs.core.windows.net/"
  credential_name = databricks_storage_credential.external.name
  comment         = "Silver layer - cleaned and masked HR data"

  depends_on = [databricks_metastore_assignment.this]
}

# Create External Location for Gold
resource "databricks_external_location" "gold" {
  name            = "gold"
  url             = "abfss://gold@${var.datalake_storage_account_name}.dfs.core.windows.net/"
  credential_name = databricks_storage_credential.external.name
  comment         = "Gold layer - aggregated HR analytics"

  depends_on = [databricks_metastore_assignment.this]
}

# Create HR Catalog
resource "databricks_catalog" "hr" {
  metastore_id = databricks_metastore.this.id
  name         = "hr_catalog"
  comment      = "HR Analytics catalog for employee data"

  depends_on = [databricks_metastore_assignment.this]
}

# Create Schemas
resource "databricks_schema" "bronze" {
  catalog_name = databricks_catalog.hr.name
  name         = "bronze"
  comment      = "Bronze schema - raw HR data with PII"
}

resource "databricks_schema" "silver" {
  catalog_name = databricks_catalog.hr.name
  name         = "silver"
  comment      = "Silver schema - cleaned and masked HR data"
}

resource "databricks_schema" "gold" {
  catalog_name = databricks_catalog.hr.name
  name         = "gold"
  comment      = "Gold schema - aggregated HR analytics"
}

resource "databricks_schema" "restricted" {
  catalog_name = databricks_catalog.hr.name
  name         = "restricted"
  comment      = "Restricted schema - pay equity and sensitive analysis"
}

# Create Groups
resource "databricks_group" "hr_analysts" {
  display_name = "hr-analysts"
}

resource "databricks_group" "hr_admins" {
  display_name = "hr-admins"
}

resource "databricks_group" "pay_equity_analysts" {
  display_name = "pay-equity-analysts"
}

# Catalog Permissions
resource "databricks_grants" "catalog" {
  catalog = databricks_catalog.hr.name

  grant {
    principal  = databricks_group.hr_admins.display_name
    privileges = ["USE_CATALOG", "USE_SCHEMA", "SELECT", "MODIFY", "CREATE_TABLE", "CREATE_VIEW"]
  }

  grant {
    principal  = databricks_group.hr_analysts.display_name
    privileges = ["USE_CATALOG", "USE_SCHEMA", "SELECT"]
  }
}

# Gold Schema Permissions - Broader access for analytics
resource "databricks_grants" "gold_schema" {
  schema = "${databricks_catalog.hr.name}.${databricks_schema.gold.name}"

  grant {
    principal  = databricks_group.hr_analysts.display_name
    privileges = ["USE_SCHEMA", "SELECT"]
  }
}

# Restricted Schema Permissions - Limited access
resource "databricks_grants" "restricted_schema" {
  schema = "${databricks_catalog.hr.name}.${databricks_schema.restricted.name}"

  grant {
    principal  = databricks_group.pay_equity_analysts.display_name
    privileges = ["USE_SCHEMA", "SELECT"]
  }
}
