#!/usr/bin/env bash
# Creates or updates everything on Azure and publishes the website. Needs az (signed in) and terraform.
#   ./deploy.sh          ./deploy.sh -auto-approve
set -euo pipefail
cd "$(dirname "$0")"
sub=$(az account show --query id -o tsv)
limit=$(az rest --method get --url "https://management.azure.com/subscriptions/$sub?api-version=2022-12-01" --query "subscriptionPolicies.spendingLimit" -o tsv)
if [ "$limit" != "On" ] && [ "${ALLOW_BILLING:-no}" != "yes" ]; then
  echo "This subscription has no spending limit, so it could cost real money. Set ALLOW_BILLING=yes if you accept that."; exit 1
fi
export ARM_SUBSCRIPTION_ID=$sub
for p in Microsoft.App Microsoft.Storage Microsoft.OperationalInsights; do az provider register --namespace $p --wait & done; wait
terraform init -input=false
terraform apply "$@"
account=$(terraform output -raw storage)
# shellcheck disable=SC2016  # $web is the literal name of the container
upload() { az storage blob upload-batch --account-name "$account" --auth-mode key -d '$web' -s ../web --only-show-errors --no-progress -o none "$@"; }
# The replayed days only fill an empty site. After that the job on Azure owns the results.
# shellcheck disable=SC2016
if [ "$(az storage blob exists --account-name "$account" --auth-mode key -c '$web' -n data/summary.json --query exists -o tsv)" != "true" ]; then
  upload --pattern 'data/*' --content-cache-control "public, max-age=60"
fi
for f in index.html style.css app.js game.js 'fonts/*'; do upload --pattern "$f" --overwrite true --content-cache-control "public, max-age=300"; done
echo "Live at $(terraform output -raw url)"
