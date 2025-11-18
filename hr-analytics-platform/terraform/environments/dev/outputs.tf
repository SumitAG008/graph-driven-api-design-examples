# Outputs for HR Analytics Platform - Dev Environment

output "resource_group_name" {
  description = "Name of the resource group"
  value       = azurerm_resource_group.main.name
}

output "databricks_workspace_url" {
  description = "URL of the Databricks workspace"
  value       = module.databricks.workspace_url
}

output "databricks_workspace_id" {
  description = "ID of the Databricks workspace"
  value       = module.databricks.workspace_id
}

output "storage_account_name" {
  description = "Name of the data lake storage account"
  value       = module.storage.datalake_name
}

output "unity_catalog_storage_name" {
  description = "Name of the Unity Catalog storage account"
  value       = module.storage.unity_catalog_name
}

output "key_vault_uri" {
  description = "URI of the Key Vault"
  value       = module.keyvault.key_vault_uri
}

output "access_connector_id" {
  description = "ID of the Databricks access connector"
  value       = module.databricks.access_connector_id
}

output "vnet_id" {
  description = "ID of the virtual network"
  value       = module.networking.vnet_id
}
