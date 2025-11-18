# Outputs for Storage Module

output "datalake_id" {
  description = "ID of the data lake storage account"
  value       = azurerm_storage_account.datalake.id
}

output "datalake_name" {
  description = "Name of the data lake storage account"
  value       = azurerm_storage_account.datalake.name
}

output "datalake_primary_dfs_endpoint" {
  description = "Primary DFS endpoint of the data lake"
  value       = azurerm_storage_account.datalake.primary_dfs_endpoint
}

output "unity_catalog_id" {
  description = "ID of the Unity Catalog storage account"
  value       = azurerm_storage_account.unity_catalog.id
}

output "unity_catalog_name" {
  description = "Name of the Unity Catalog storage account"
  value       = azurerm_storage_account.unity_catalog.name
}

output "bronze_container_name" {
  description = "Name of the bronze container"
  value       = azurerm_storage_data_lake_gen2_filesystem.bronze.name
}

output "silver_container_name" {
  description = "Name of the silver container"
  value       = azurerm_storage_data_lake_gen2_filesystem.silver.name
}

output "gold_container_name" {
  description = "Name of the gold container"
  value       = azurerm_storage_data_lake_gen2_filesystem.gold.name
}

output "unity_metastore_container_name" {
  description = "Name of the Unity metastore container"
  value       = azurerm_storage_data_lake_gen2_filesystem.unity_metastore.name
}
