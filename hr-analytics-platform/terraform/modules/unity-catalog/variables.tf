# Variables for Unity Catalog Module

variable "project_name" {
  description = "Project name for resource naming"
  type        = string
}

variable "region" {
  description = "Azure region for metastore"
  type        = string
}

variable "unity_container_name" {
  description = "Name of the Unity Catalog container"
  type        = string
}

variable "unity_storage_account_name" {
  description = "Name of the Unity Catalog storage account"
  type        = string
}

variable "datalake_storage_account_name" {
  description = "Name of the data lake storage account"
  type        = string
}

variable "databricks_workspace_id" {
  description = "ID of the Databricks workspace"
  type        = string
}

variable "access_connector_id" {
  description = "ID of the Databricks access connector"
  type        = string
}

variable "metastore_admin_group" {
  description = "Admin group for the metastore"
  type        = string
  default     = "account users"
}

variable "force_destroy" {
  description = "Force destroy metastore and all contents"
  type        = bool
  default     = false
}
