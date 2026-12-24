terraform {
  required_version = ">= 1.11"
  required_providers {
    azurerm = { source = "hashicorp/azurerm", version = "~> 4.0" }
    azapi   = { source = "Azure/azapi", version = "~> 2.0" }
  }
}

provider "azurerm" {
  features {}
  resource_provider_registrations = "none" # deploy.sh registers the ones this needs
}

resource "azurerm_resource_group" "this" {
  name     = "gridarb-arena"
  location = var.location
}

# ---- the public website and all results: static files, so there is no server to run, pay for or break into ----
resource "azurerm_storage_account" "this" {
  name                            = var.storage_name
  resource_group_name             = azurerm_resource_group.this.name
  location                        = azurerm_resource_group.this.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  min_tls_version                 = "TLS1_2"
  https_traffic_only_enabled      = true
  allow_nested_items_to_be_public = false
  blob_properties {
    delete_retention_policy { days = 14 }
  }
}

resource "azurerm_storage_account_static_website" "this" {
  storage_account_id = azurerm_storage_account.this.id
  index_document     = "index.html"
  error_404_document = "index.html"
}

# ---- the daily forecast: a container that exists for a few minutes a day ----
resource "azurerm_log_analytics_workspace" "this" {
  name                = "gridarb-arena"
  resource_group_name = azurerm_resource_group.this.name
  location            = azurerm_resource_group.this.location
  retention_in_days   = 30
  daily_quota_gb      = 0.1 # stays inside the free allowance
}

# azapi, because azurerm cannot set environmentMode yet. New subscriptions get an "Express" environment by default, and
# that kind has no scheduled jobs. The Consumption profile is billed per second and costs nothing while idle.
resource "azapi_resource" "environment" {
  type      = "Microsoft.App/managedEnvironments@2026-07-01"
  name      = "arena"
  parent_id = azurerm_resource_group.this.id
  location  = azurerm_resource_group.this.location

  schema_validation_enabled = false
  body = {
    properties = {
      environmentMode  = "WorkloadProfiles"
      workloadProfiles = [{ name = "Consumption", workloadProfileType = "Consumption" }]
      appLogsConfiguration = {
        destination               = "log-analytics"
        logAnalyticsConfiguration = { customerId = azurerm_log_analytics_workspace.this.workspace_id }
      }
    }
  }
  sensitive_body = {
    properties = {
      appLogsConfiguration = {
        logAnalyticsConfiguration = { sharedKey = azurerm_log_analytics_workspace.this.primary_shared_key }
      }
    }
  }
}

resource "azurerm_container_app_job" "daily" {
  name                         = "daily"
  resource_group_name          = azurerm_resource_group.this.name
  location                     = azurerm_resource_group.this.location
  container_app_environment_id = azapi_resource.environment.id
  workload_profile_name        = "Consumption"
  replica_timeout_in_seconds   = 1800
  replica_retry_limit          = 1

  identity { type = "SystemAssigned" } # no keys or passwords anywhere

  # UTC. Three chances to forecast before noon in Berlin, summer and winter, then one run to settle the published result.
  # A run with nothing left to do ends within seconds.
  schedule_trigger_config {
    cron_expression = "5 7,8,9,17 * * *"
  }

  template {
    container {
      name   = "arena"
      image  = var.image
      cpu    = 4
      memory = "8Gi"
      args   = [trimsuffix(azurerm_storage_account.this.primary_blob_endpoint, "/")]
    }
  }
}

resource "azurerm_role_assignment" "write_results" {
  scope                = azurerm_storage_account.this.id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = azurerm_container_app_job.daily.identity[0].principal_id
}

output "url" { value = azurerm_storage_account.this.primary_web_endpoint }
output "storage" { value = azurerm_storage_account.this.name }
