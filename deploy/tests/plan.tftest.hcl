# terraform test: a mocked Azure, so it needs no account and costs nothing.
mock_provider "azurerm" {}
mock_provider "azapi" {}

run "job_is_cheap_and_keyless" {
  command = plan
  assert {
    condition     = azurerm_container_app_job.daily.identity[0].type == "SystemAssigned"
    error_message = "The job must sign in with its managed identity."
  }
  assert {
    condition     = azurerm_container_app_job.daily.replica_timeout_in_seconds <= 1800
    error_message = "A hanging run must not eat the free monthly allowance."
  }
  assert {
    condition     = azurerm_storage_account.this.allow_nested_items_to_be_public == false && azurerm_storage_account.this.https_traffic_only_enabled
    error_message = "Only the website itself is public, and only over HTTPS."
  }
  assert {
    condition     = azapi_resource.environment.body.properties.environmentMode == "WorkloadProfiles"
    error_message = "Express environments have no scheduled jobs."
  }
}
