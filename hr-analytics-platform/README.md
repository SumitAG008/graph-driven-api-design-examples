# HR Analytics Platform

Enterprise HR Analytics Platform built on Azure Databricks with Unity Catalog governance.

## Overview

This project provides a complete, production-ready HR data platform covering:

- **Infrastructure as Code** - Terraform modules for Azure Databricks
- **Data Governance** - Unity Catalog with fine-grained access control
- **ETL Pipelines** - Medallion architecture (Bronze/Silver/Gold)
- **HR Analytics** - Attrition prediction, pay equity, workforce metrics
- **CI/CD** - GitHub Actions with OIDC authentication

## Project Structure

```
hr-analytics-platform/
├── terraform/
│   ├── modules/
│   │   ├── networking/      # VNet, Subnets, NSGs
│   │   ├── databricks/      # Workspace, Access Connector
│   │   ├── storage/         # ADLS Gen2, Containers
│   │   ├── keyvault/        # Secret management
│   │   ├── unity-catalog/   # Metastore, Catalogs
│   │   └── private-link/    # Private Endpoints
│   └── environments/
│       └── dev/             # Dev environment
├── .github/workflows/
│   ├── terraform.yml        # Infrastructure CI/CD
│   └── databricks-deploy.yml # Notebook deployment
├── databricks/
│   ├── notebooks/           # ETL notebooks
│   ├── jobs/                # Job definitions
│   └── tests/               # Unit tests
├── sample-data/             # Sample HR data
└── docs/                    # Documentation
```

## Quick Start

### Prerequisites

- Azure subscription
- Terraform >= 1.5.0
- Azure CLI
- Databricks CLI

### Deploy Infrastructure

```bash
# Login to Azure
az login
az account set --subscription "your-subscription"

# Initialize and deploy
cd terraform/environments/dev
terraform init
terraform plan -out=tfplan
terraform apply tfplan
```

### Run Pipeline

```bash
# Upload sample data
az storage blob upload-batch \
  --account-name hranalyticsdatalakedev \
  --destination bronze/raw/employees \
  --source sample-data

# Deploy notebooks
databricks workspace import-dir \
  databricks/notebooks \
  /Shared/hr-analytics \
  --overwrite
```

## Key Features

### Data Governance
- Unity Catalog three-level namespace
- PII masking in Silver layer
- Column-level security
- Audit logging

### Security
- VNet injection
- Private endpoints
- Managed identities
- Key Vault integration

### Analytics
- Workforce metrics by department
- Diversity indices
- Compensation bands
- Attrition risk scores

## Documentation

See [docs/HR_ANALYTICS_PLATFORM_GUIDE.md](docs/HR_ANALYTICS_PLATFORM_GUIDE.md) for:
- Detailed architecture
- Terraform explanations
- HR use cases
- Interview preparation
- Problem scenarios

## Testing

```bash
# Run unit tests
cd databricks/tests
pytest test_hr_transformations.py -v
```

## License

This project is for educational purposes.
