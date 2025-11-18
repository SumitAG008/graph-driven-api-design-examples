# Databricks Module for HR Analytics Platform
# Creates Databricks Workspace with VNet Injection and Access Connector

# Databricks Workspace with VNet Injection
resource "azurerm_databricks_workspace" "workspace" {
  name                        = "${var.project_name}-dbw-${var.environment}"
  resource_group_name         = var.resource_group_name
  location                    = var.location
  sku                         = var.databricks_sku
  managed_resource_group_name = "${var.project_name}-dbw-managed-rg-${var.environment}"

  # Enable required features
  infrastructure_encryption_enabled     = true
  public_network_access_enabled         = var.public_network_access_enabled
  network_security_group_rules_required = "NoAzureDatabricksRules"

  custom_parameters {
    no_public_ip                                         = true
    virtual_network_id                                   = var.vnet_id
    public_subnet_name                                   = var.public_subnet_name
    private_subnet_name                                  = var.private_subnet_name
    public_subnet_network_security_group_association_id  = var.public_subnet_nsg_association_id
    private_subnet_network_security_group_association_id = var.private_subnet_nsg_association_id
    storage_account_name                                 = var.dbfs_storage_account_name
    storage_account_sku_name                             = "Standard_GRS"
  }

  tags = var.tags
}

# Databricks Access Connector for Unity Catalog
resource "azurerm_databricks_access_connector" "unity" {
  name                = "${var.project_name}-access-connector-${var.environment}"
  resource_group_name = var.resource_group_name
  location            = var.location

  identity {
    type = "SystemAssigned"
  }

  tags = var.tags
}
