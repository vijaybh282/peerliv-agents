#!/usr/bin/env bash
# Compare the settings of the dev and prod apps and report what differs.
#
# READ-ONLY, and it only ever shows setting NAMES and whether each is a secret reference. It never prints a
# value (so it is safe to paste its output anywhere), and it changes nothing in Azure.
#
# Needs the Azure CLI and `az login`. Run from anywhere (Git Bash on Windows works):
#
#     bash scripts/compare_environments.sh
#
# What it reports for every dev/prod pair:
#   * settings only in dev, and only in prod (some are intended: see ENVIRONMENTS.md)
#   * settings stored as a secret in one environment but as plain text in the other
#   * settings that look like credentials (KEY, TOKEN, SECRET, PASSWORD, CONNECTION_STRING) but are plain text
set -uo pipefail
export LC_ALL=C   # one sort order for sort, comm and join

DEV_RG="${DEV_RG:-hc-dev-rg}"
PROD_RG="${PROD_RG:-hc-prod-rg}"

# dev app : prod app  (Container Apps)
CONTAINER_APPS=(
  "peerliv-health-nav:peerliv-health-nav-prod"
  "peerliv-moderation:peerliv-moderation-prod"
  "peerliv-engagement:peerliv-engagement-prod"
  "peerliv-mcp-server:peerliv-mcp-server-prod"
)
# dev app : prod app  (App Services; their settings have no secret/plain marker)
WEB_APPS=(
  "hc-api-dev:peerliv-api-prod"
)

if ! az account show >/dev/null 2>&1; then
  echo "Not logged in to Azure. Run: az login" >&2
  exit 2
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

CREDENTIAL_LIKE='KEY|TOKEN|SECRET|PASSWORD|CONNECTION_STRING'

# name <TAB> secretRef-or-plain, sorted
container_settings() { # rg app
  az containerapp show -g "$1" -n "$2" \
    --query "properties.template.containers[0].env[].[name, secretRef || 'plain']" -o tsv 2>/dev/null | sort
}

names_of() { cut -f1 "$1"; }

report_names() { # label dev-file prod-file
  local only_dev only_prod
  only_dev="$(comm -23 <(names_of "$2") <(names_of "$3") | tr '\n' ' ')"
  only_prod="$(comm -13 <(names_of "$2") <(names_of "$3") | tr '\n' ' ')"
  echo "  only in DEV : ${only_dev:-(none)}"
  echo "  only in PROD: ${only_prod:-(none)}"
}

for pair in "${CONTAINER_APPS[@]}"; do
  dev_app="${pair%%:*}"; prod_app="${pair##*:}"
  container_settings "$DEV_RG" "$dev_app" >"$work/dev.tsv"
  container_settings "$PROD_RG" "$prod_app" >"$work/prod.tsv"
  echo "=== $dev_app (dev, $(wc -l <"$work/dev.tsv") settings)  vs  $prod_app (prod, $(wc -l <"$work/prod.tsv") settings)"
  if [ ! -s "$work/dev.tsv" ] || [ ! -s "$work/prod.tsv" ]; then
    echo "  could not read one of the apps (check the names and your access)"
    continue
  fi
  report_names "$dev_app" "$work/dev.tsv" "$work/prod.tsv"

  mismatched="$(join -t $'\t' "$work/dev.tsv" "$work/prod.tsv" |
    awk -F'\t' '($2=="plain") != ($3=="plain") {printf "%s(%s in dev, %s in prod) ", $1, ($2=="plain"?"plain":"secret"), ($3=="plain"?"plain":"secret")}')"
  echo "  secret in one, plain in the other: ${mismatched:-(none)}"

  for env in dev prod; do
    plain_creds="$(awk -F'\t' -v re="$CREDENTIAL_LIKE" '$2=="plain" && $1 ~ re {print $1}' "$work/$env.tsv" | tr '\n' ' ')"
    [ -n "$plain_creds" ] && echo "  WARNING credential-like setting stored as plain text in $env: $plain_creds"
  done
done

for pair in "${WEB_APPS[@]}"; do
  dev_app="${pair%%:*}"; prod_app="${pair##*:}"
  az webapp config appsettings list -g "$DEV_RG" -n "$dev_app" --query "[].name" -o tsv 2>/dev/null | sort >"$work/dev.names"
  az webapp config appsettings list -g "$PROD_RG" -n "$prod_app" --query "[].name" -o tsv 2>/dev/null | sort >"$work/prod.names"
  echo "=== $dev_app (dev, $(wc -l <"$work/dev.names") settings)  vs  $prod_app (prod, $(wc -l <"$work/prod.names") settings)"
  echo "  only in DEV : $(comm -23 "$work/dev.names" "$work/prod.names" | tr '\n' ' ')"
  echo "  only in PROD: $(comm -13 "$work/dev.names" "$work/prod.names" | tr '\n' ' ')"
done

echo
echo "Only names are shown. See ENVIRONMENTS.md for which differences are intended."
