# Outputs for Networking Module

output "vnet_id" {
  description = "ID of the virtual network"
  value       = azurerm_virtual_network.databricks_vnet.id
}

output "vnet_name" {
  description = "Name of the virtual network"
  value       = azurerm_virtual_network.databricks_vnet.name
}

output "public_subnet_id" {
  description = "ID of the public subnet"
  value       = azurerm_subnet.public.id
}

output "public_subnet_name" {
  description = "Name of the public subnet"
  value       = azurerm_subnet.public.name
}

output "private_subnet_id" {
  description = "ID of the private subnet"
  value       = azurerm_subnet.private.id
}

output "private_subnet_name" {
  description = "Name of the private subnet"
  value       = azurerm_subnet.private.name
}

output "private_endpoint_subnet_id" {
  description = "ID of the private endpoint subnet"
  value       = azurerm_subnet.private_endpoint.id
}

output "nsg_id" {
  description = "ID of the network security group"
  value       = azurerm_network_security_group.databricks_nsg.id
}

output "public_subnet_nsg_association_id" {
  description = "ID of the public subnet NSG association"
  value       = azurerm_subnet_network_security_group_association.public.id
}

output "private_subnet_nsg_association_id" {
  description = "ID of the private subnet NSG association"
  value       = azurerm_subnet_network_security_group_association.private.id
}
