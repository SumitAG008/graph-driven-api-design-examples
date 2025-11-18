# Variables for HR Analytics Platform - Dev Environment

variable "project_name" {
  description = "Project name for resource naming"
  type        = string
  default     = "hranalytics"
}

variable "environment" {
  description = "Environment name"
  type        = string
  default     = "dev"
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "eastus"
}

variable "tags" {
  description = "Tags to apply to all resources"
  type        = map(string)
  default = {
    Project     = "HR-Analytics-Platform"
    Environment = "Development"
    ManagedBy   = "Terraform"
    Domain      = "HR"
    CostCenter  = "HR-IT"
  }
}
