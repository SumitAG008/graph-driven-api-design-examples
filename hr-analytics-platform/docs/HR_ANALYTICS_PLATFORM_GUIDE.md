# HR Analytics Platform - Complete Learning Guide

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Terraform Infrastructure](#terraform-infrastructure)
4. [Unity Catalog Configuration](#unity-catalog-configuration)
5. [HR Use Cases](#hr-use-cases)
6. [Security & Compliance](#security--compliance)
7. [Interview Preparation](#interview-preparation)

---

## Project Overview

### What This Project Covers
This is a comprehensive end-to-end HR Analytics Platform built on Azure Databricks, covering:

- **Infrastructure as Code** with Terraform
- **Unity Catalog** for data governance
- **Medallion Architecture** (Bronze/Silver/Gold)
- **CI/CD Pipelines** with GitHub Actions
- **HR Domain** specific analytics

### Business Value
- Reduce employee turnover by identifying at-risk employees
- Ensure pay equity compliance
- Provide real-time workforce analytics
- Protect sensitive HR data with proper governance

---

## Architecture

### High-Level Architecture
```
┌─────────────────────────────────────────────────────────────────┐
│                    HR DATA & ANALYTICS PLATFORM                  │
├─────────────────────────────────────────────────────────────────┤
│  SOURCE SYSTEMS           DATA LAKE                              │
│  ┌──────────┐            ┌─────────────────────────────────┐    │
│  │ Workday  │──┐         │        ADLS Gen2                │    │
│  │  (HRIS)  │  │         │  ┌───────┐ ┌───────┐ ┌───────┐  │    │
│  └──────────┘  │ Ingest  │  │Bronze │ │Silver │ │ Gold  │  │    │
│  ┌──────────┐  ├────────▶│  │ Raw   │ │Cleaned│ │ Aggr  │  │    │
│  │ Payroll  │  │         │  │ PII   │ │Masked │ │No PII │  │    │
│  │ System   │──┘         │  └───────┘ └───────┘ └───────┘  │    │
│  └──────────┘            └─────────────────────────────────┘    │
│                                       │                         │
│                                       ▼                         │
│                          ┌─────────────────────────────────┐    │
│                          │      Azure Databricks           │    │
│                          │  ┌─────────────────────────┐    │    │
│                          │  │    Unity Catalog        │    │    │
│                          │  │  - Data Governance      │    │    │
│                          │  │  - Access Control       │    │    │
│                          │  │  - PII Masking          │    │    │
│                          │  └─────────────────────────┘    │    │
│                          └─────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow
1. **Ingest** → Raw HR data lands in Bronze layer with full PII
2. **Transform** → Data cleaned, deduplicated, PII masked in Silver
3. **Aggregate** → Business metrics calculated in Gold (no PII)
4. **Consume** → Dashboards and ML models use Gold layer

---

## Terraform Infrastructure

### Why Terraform?
Terraform provides:
- **Reproducibility** - Same infrastructure every time
- **Version Control** - Track all changes in Git
- **Compliance** - Audit trail of infrastructure changes
- **Automation** - CI/CD integration

### Module Structure
```
terraform/
├── modules/
│   ├── networking/    # VNet, Subnets, NSGs
│   ├── databricks/    # Workspace, Access Connector
│   ├── storage/       # ADLS Gen2, Containers
│   ├── keyvault/      # Secret management
│   ├── unity-catalog/ # Metastore, Catalogs, Schemas
│   └── private-link/  # Private Endpoints
└── environments/
    └── dev/           # Dev environment configuration
```

### Key Terraform Concepts

#### 1. Resources
```hcl
resource "azurerm_databricks_workspace" "workspace" {
  name                = "hr-analytics-dbw"
  resource_group_name = azurerm_resource_group.main.name
  location            = "eastus"
  sku                 = "premium"
}
```

#### 2. Modules
```hcl
module "networking" {
  source = "../../modules/networking"

  project_name = "hranalytics"
  environment  = "dev"
  location     = "eastus"
}
```

#### 3. Outputs
```hcl
output "databricks_workspace_url" {
  value = azurerm_databricks_workspace.workspace.workspace_url
}
```

### Deployment Commands
```bash
# Initialize
terraform init

# Plan changes
terraform plan -out=tfplan

# Apply changes
terraform apply tfplan
```

---

## Unity Catalog Configuration

### Three-Level Namespace
```
hr_catalog.silver.employees
   │         │        │
   │         │        └── Table
   │         └── Schema
   └── Catalog
```

### Schema Strategy for HR
- **bronze** - Raw data with PII (restricted access)
- **silver** - Cleaned data with masked PII (analyst access)
- **gold** - Aggregated metrics (self-service access)
- **restricted** - Pay equity, sensitive analysis (very limited)

### Access Control Example
```sql
-- Grant analysts access to Gold layer only
GRANT USE CATALOG ON CATALOG hr_catalog TO `hr-analysts`;
GRANT USE SCHEMA ON SCHEMA hr_catalog.gold TO `hr-analysts`;
GRANT SELECT ON SCHEMA hr_catalog.gold TO `hr-analysts`;

-- Restrict Bronze layer to data engineers
GRANT ALL PRIVILEGES ON SCHEMA hr_catalog.bronze TO `hr-data-engineers`;
```

---

## HR Use Cases

### Use Case 1: Attrition Risk Prediction

**Business Problem:**
- 18% turnover vs 12% industry average
- $50K cost per departure
- Need to identify at-risk employees

**Technical Approach:**
1. Create features from multiple data sources
2. Build classification model (Random Forest)
3. Generate risk scores without exposing PII
4. Recommend interventions

**Key Features:**
- Tenure months
- Compa-ratio (salary vs market)
- Days since promotion
- Performance rating trend
- Manager relationship stability

### Use Case 2: Pay Equity Analysis

**Business Problem:**
- Legal compliance requirements
- Need to identify unexplained pay gaps

**Technical Approach:**
1. Regression analysis with log-transformed salaries
2. Control for legitimate factors (job, experience, location)
3. Analyze protected characteristics
4. Calculate remediation costs

**Security Considerations:**
- Demographics data in restricted schema
- Column-level masking
- Full audit trail
- Aggregated results only

### Use Case 3: Real-Time Headcount

**Business Problem:**
- Finance needs daily headcount
- Manual process takes 2 days
- Inconsistencies between systems

**Technical Approach:**
1. Daily snapshot from HRIS
2. Reconcile with Finance system
3. Automated variance alerts
4. Drill-down capability

---

## Security & Compliance

### PII Protection Layers

1. **Network Layer**
   - VNet injection
   - Private endpoints
   - NSGs

2. **Identity Layer**
   - Azure AD authentication
   - Managed identities
   - Service principals

3. **Data Layer**
   - Unity Catalog access controls
   - Column masking
   - Row-level security

4. **Encryption**
   - At-rest (Azure Storage encryption)
   - In-transit (TLS 1.2)

### GDPR Compliance

**Right to Access:**
- Automated data extraction pipeline
- Subject access request workflow

**Right to Erasure:**
- Soft delete with propagation
- Delta Lake vacuum for hard delete

**Data Minimization:**
- Document business justification
- Annual review of data retention

---

## Interview Preparation

### Key Technical Questions

#### Q: Why Terraform over ARM templates?
**A:** Terraform provides:
- Multi-provider support (Azure + Databricks)
- State management for drift detection
- Better readability with HCL
- Module ecosystem

#### Q: Explain Unity Catalog's permission model
**A:** Unity Catalog uses hierarchical permissions:
```
CATALOG → SCHEMA → TABLE
Users need permissions at each level:
- USE CATALOG
- USE SCHEMA
- SELECT
```

#### Q: How do you handle PII in the data lake?
**A:** Defense in depth:
- Bronze: Full PII, restricted access
- Silver: Tokenized/masked PII
- Gold: No PII, aggregated only
- Plus: Column masking, audit logging

### HR Domain Questions

#### Q: How do you calculate turnover rate?
**A:**
```
Turnover = (Terminations / Average Headcount) × 100

Key considerations:
- Use true average (daily headcount / days)
- Separate voluntary vs involuntary
- Annualize correctly: 1 - (1 - monthly)^12
```

#### Q: How do you ensure pay equity analysis is compliant?
**A:**
- Full audit trail of methodology
- Statistical rigor (regression)
- Aggregated results only
- Restricted access to demographics
- Legal review of findings

### Problem-Solving Scenarios

#### Scenario: Delta Lake transaction log corruption
**Diagnosis:**
- Parse _delta_log directory
- Identify missing versions
- Check _last_checkpoint

**Solution:**
- Restore from checkpoint
- Reconstruct from Parquet files
- DEEP CLONE to new table

#### Scenario: Unity Catalog identity mismatch
**Root Cause:**
- Case sensitivity in principals
- Different Azure AD claims

**Solution:**
- Normalize identities at account level
- Use groups instead of individual grants
- Configure consistent claim transformations

---

## Quick Reference

### Terraform Commands
```bash
terraform init          # Initialize
terraform plan          # Preview changes
terraform apply         # Apply changes
terraform state list    # List resources
terraform destroy       # Tear down
```

### Databricks CLI
```bash
databricks workspace list /
databricks jobs list
databricks secrets list-scopes
```

### Unity Catalog SQL
```sql
-- Show grants
SHOW GRANTS ON CATALOG hr_catalog;

-- Create external location
CREATE EXTERNAL LOCATION bronze_loc
URL 'abfss://bronze@storage.dfs.core.windows.net/'
WITH (STORAGE CREDENTIAL azure_cred);

-- Query with catalog context
USE CATALOG hr_catalog;
USE SCHEMA gold;
SELECT * FROM workforce_metrics;
```

---

## Getting Started

### Prerequisites
1. Azure subscription
2. Terraform 1.5+
3. Azure CLI
4. Databricks CLI

### Deployment Steps
```bash
# 1. Configure Azure credentials
az login

# 2. Initialize Terraform
cd terraform/environments/dev
terraform init

# 3. Deploy infrastructure
terraform plan -out=tfplan
terraform apply tfplan

# 4. Upload sample data
az storage blob upload-batch \
  --destination bronze/raw/employees \
  --source sample-data

# 5. Run Databricks notebooks
# Execute 01_bronze_ingestion.py
# Execute 02_silver_transform.py
# Execute 03_gold_analytics.py
```

---

## Summary

This project demonstrates:

| Skill | Implementation |
|-------|----------------|
| Infrastructure as Code | Terraform modules for Azure + Databricks |
| Data Governance | Unity Catalog with fine-grained access |
| Data Engineering | Medallion architecture with Delta Lake |
| Security | PII masking, encryption, audit logging |
| CI/CD | GitHub Actions with OIDC |
| HR Domain | Attrition, pay equity, headcount |

Use this as a foundation for Platform Engineer interviews and real-world implementations.
