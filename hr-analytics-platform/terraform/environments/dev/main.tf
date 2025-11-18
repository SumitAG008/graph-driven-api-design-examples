# HR Analytics Platform - Development Environment
# Main Terraform configuration that orchestrates all modules

terraform {
  required_version = ">= 1.5.0"

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.80"
    }
    azuread = {
      source  = "hashicorp/azuread"
      version = "~> 2.45"
    }
    databricks = {
      source  = "databricks/databricks"
      version = "~> 1.30"
    }
  }

  backend "azurerm" {
    resource_group_name  = "terraform-state-rg"
    storage_account_name = "yourterraformstate"
    container_name       = "tfstate"
    key                  = "hr-analytics-dev.tfstate"
  }
}

provider "azurerm" {
  features {
    key_vault {
      purge_soft_delete_on_destroy = false
    }
  }
}

provider "azuread" {}

# Data sources
data "azurerm_client_config" "current" {}

# Resource Group
resource "azurerm_resource_group" "main" {
  name     = "${var.project_name}-rg-${var.environment}"
  location = var.location
  tags     = var.tags
}

# Networking Module
module "networking" {
  source = "../../modules/networking"

  project_name        = var.project_name
  environment         = var.environment
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name
  tags                = var.tags
}

# Storage Module
module "storage" {
  source = "../../modules/storage"

  project_name        = var.project_name
  environment         = var.environment
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name
  replication_type    = "LRS"
  allowed_subnet_ids  = [module.networking.private_endpoint_subnet_id]
  tags                = var.tags
}

# Databricks Module
module "databricks" {
  source = "../../modules/databricks"

  project_name                      = var.project_name
  environment                       = var.environment
  location                          = var.location
  resource_group_name               = azurerm_resource_group.main.name
  databricks_sku                    = "premium"
  public_network_access_enabled     = true
  vnet_id                           = module.networking.vnet_id
  public_subnet_name                = module.networking.public_subnet_name
  private_subnet_name               = module.networking.private_subnet_name
  public_subnet_nsg_association_id  = module.networking.public_subnet_nsg_association_id
  private_subnet_nsg_association_id = module.networking.private_subnet_nsg_association_id
  tags                              = var.tags
}

# Key Vault Module
module "keyvault" {
  source = "../../modules/keyvault"

  project_name            = var.project_name
  environment             = var.environment
  location                = var.location
  resource_group_name     = azurerm_resource_group.main.name
  allowed_subnet_ids      = [module.networking.private_endpoint_subnet_id]
  databricks_principal_id = module.databricks.access_connector_principal_id
  tags                    = var.tags
}

# Grant Storage Access to Databricks Access Connector
resource "azurerm_role_assignment" "storage_contributor" {
  scope                = module.storage.datalake_id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = module.databricks.access_connector_principal_id
}

resource "azurerm_role_assignment" "unity_storage_contributor" {
  scope                = module.storage.unity_catalog_id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = module.databricks.access_connector_principal_id
}
