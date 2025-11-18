# Outputs for Private Link Module

output "databricks_dns_zone_id" {
  description = "ID of the Databricks private DNS zone"
  value       = azurerm_private_dns_zone.databricks.id
}

output "blob_dns_zone_id" {
  description = "ID of the blob private DNS zone"
  value       = azurerm_private_dns_zone.blob.id
}

output "dfs_dns_zone_id" {
  description = "ID of the DFS private DNS zone"
  value       = azurerm_private_dns_zone.dfs.id
}

output "databricks_private_endpoint_ip" {
  description = "Private IP of the Databricks endpoint"
  value       = azurerm_private_endpoint.databricks_ui.private_service_connection[0].private_ip_address
}

output "storage_private_endpoint_ip" {
  description = "Private IP of the storage endpoint"
  value       = azurerm_private_endpoint.storage_dfs.private_service_connection[0].private_ip_address
}
