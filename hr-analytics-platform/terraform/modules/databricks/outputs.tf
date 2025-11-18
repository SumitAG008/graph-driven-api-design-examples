# Outputs for Databricks Module

output "workspace_id" {
  description = "ID of the Databricks workspace"
  value       = azurerm_databricks_workspace.workspace.id
}

output "workspace_url" {
  description = "URL of the Databricks workspace"
  value       = azurerm_databricks_workspace.workspace.workspace_url
}

output "managed_resource_group_id" {
  description = "ID of the managed resource group"
  value       = azurerm_databricks_workspace.workspace.managed_resource_group_id
}

output "access_connector_id" {
  description = "ID of the access connector"
  value       = azurerm_databricks_access_connector.unity.id
}

output "access_connector_principal_id" {
  description = "Principal ID of the access connector managed identity"
  value       = azurerm_databricks_access_connector.unity.identity[0].principal_id
}
