#!/usr/bin/env bash
set -euo pipefail

container_app="${1:?container app name is required}"
otel_service_name="${2:?OpenTelemetry service name is required}"
resource_group="${3:-hc-dev-rg}"
insights_name="${4:-hc-api-dev}"
insights_resource_group="${5:-hc-dev-rg}"
project_endpoint="${6:-https://peerliv-ai-dev.services.ai.azure.com/api/projects/peerliv-ai-dev}"
secret_name="applicationinsights-connection-string"

connection_string="$(az resource show \
  --resource-group "$insights_resource_group" \
  --resource-type Microsoft.Insights/components \
  --name "$insights_name" \
  --query properties.ConnectionString \
  --output tsv)"

if [[ -z "$connection_string" ]]; then
  echo "Application Insights connection string was not returned." >&2
  exit 1
fi

az containerapp secret set \
  --name "$container_app" \
  --resource-group "$resource_group" \
  --secrets "$secret_name=$connection_string" \
  --output none

az containerapp update \
  --name "$container_app" \
  --resource-group "$resource_group" \
  --set-env-vars \
    APP_ENV=dev \
    AZURE_OBSERVABILITY_ENABLED=true \
    "APPLICATIONINSIGHTS_CONNECTION_STRING=secretref:$secret_name" \
    "AZURE_AI_PROJECT_ENDPOINT=$project_endpoint" \
    "OTEL_SERVICE_NAME=$otel_service_name" \
    PEERLIV_TRACE_SAMPLE_RATE=1.0 \
    PEERLIV_TRACE_CONTENT_ENABLED=false \
  --output none

unset connection_string

enabled="$(az containerapp show \
  --name "$container_app" \
  --resource-group "$resource_group" \
  --query "properties.template.containers[0].env[?name=='AZURE_OBSERVABILITY_ENABLED'].value | [0]" \
  --output tsv)"

if [[ "$enabled" != "true" ]]; then
  echo "Azure observability configuration verification failed for $container_app." >&2
  exit 1
fi

echo "Azure observability configured for $container_app with content capture disabled."
