terraform {
  required_version = ">= 1.9"
  required_providers {
    azurerm = { source = "hashicorp/azurerm", version = "~> 4.23" }
  }
}

variable "subscription_id" {}
variable "location" { default = "centralindia" }
variable "tag" { default = "v1" }

provider "azurerm" {
  features {}
  subscription_id                 = var.subscription_id
  resource_provider_registrations = "none"
  resource_providers_to_register  = ["Microsoft.App", "Microsoft.ContainerRegistry", "Microsoft.ManagedIdentity", "Microsoft.OperationalInsights"]
}

resource "azurerm_resource_group" "main" {
  name     = "aquaops"
  location = var.location
}

resource "azurerm_container_registry" "main" {
  name                = "aquaops${substr(sha1(var.subscription_id), 0, 10)}"
  resource_group_name = azurerm_resource_group.main.name
  location            = var.location
  sku                 = "Standard" # the size that is free for 12 months
}

# The apps pull their images with this identity, so there is no registry password anywhere.
resource "azurerm_user_assigned_identity" "apps" {
  name                = "aquaops-apps"
  resource_group_name = azurerm_resource_group.main.name
  location            = var.location
}

resource "azurerm_role_assignment" "pull" {
  scope                = azurerm_container_registry.main.id
  role_definition_name = "AcrPull"
  principal_id         = azurerm_user_assigned_identity.apps.principal_id
}

resource "azurerm_log_analytics_workspace" "main" {
  name                = "aquaops-logs"
  resource_group_name = azurerm_resource_group.main.name
  location            = var.location
  retention_in_days   = 30
  daily_quota_gb      = 0.1
}

resource "azurerm_container_app_environment" "main" {
  name                       = "aquaops"
  resource_group_name        = azurerm_resource_group.main.name
  location                   = var.location
  log_analytics_workspace_id = azurerm_log_analytics_workspace.main.id
}

resource "azurerm_container_app" "app" {
  for_each                     = { api = 8000, dashboard = 8501 }
  name                         = "aquaops-${each.key}"
  resource_group_name          = azurerm_resource_group.main.name
  container_app_environment_id = azurerm_container_app_environment.main.id
  revision_mode                = "Single"
  depends_on                   = [azurerm_role_assignment.pull]

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.apps.id]
  }
  registry {
    server   = azurerm_container_registry.main.login_server
    identity = azurerm_user_assigned_identity.apps.id
  }
  ingress {
    external_enabled = true
    target_port      = each.value
    traffic_weight {
      percentage      = 100
      latest_revision = true
    }
  }
  # No replicas when nobody is using it, and never more than one: this keeps it inside the free allowance.
  template {
    min_replicas = 0
    max_replicas = 1
    container {
      name   = each.key
      image  = "${azurerm_container_registry.main.login_server}/aquaops-${each.key}:${var.tag}"
      cpu    = 1
      memory = "2Gi"
    }
  }
}

output "registry" { value = azurerm_container_registry.main.login_server }
output "urls" { value = { for name, app in azurerm_container_app.app : name => "https://${app.ingress[0].fqdn}" } }
