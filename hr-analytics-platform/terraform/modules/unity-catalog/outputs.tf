# Outputs for Unity Catalog Module

output "metastore_id" {
  description = "ID of the Unity Catalog metastore"
  value       = databricks_metastore.this.id
}

output "catalog_name" {
  description = "Name of the HR catalog"
  value       = databricks_catalog.hr.name
}

output "storage_credential_name" {
  description = "Name of the storage credential"
  value       = databricks_storage_credential.external.name
}

output "bronze_schema_name" {
  description = "Name of the bronze schema"
  value       = databricks_schema.bronze.name
}

output "silver_schema_name" {
  description = "Name of the silver schema"
  value       = databricks_schema.silver.name
}

output "gold_schema_name" {
  description = "Name of the gold schema"
  value       = databricks_schema.gold.name
}

output "restricted_schema_name" {
  description = "Name of the restricted schema"
  value       = databricks_schema.restricted.name
}
