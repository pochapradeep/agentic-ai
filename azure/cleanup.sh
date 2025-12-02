#!/bin/bash
# Cleanup script for Azure Container Apps resources

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration (must match deploy.sh)
RESOURCE_GROUP="deep-rag-rg"
LOCATION="eastus"
CONTAINER_APP_NAME="deep-rag-api"
ENVIRONMENT_NAME="deep-rag-env"
# ACR names must be alphanumeric only, 5-50 characters, no dashes
# Remove dashes and replace 'rg' with 'acr' to create valid ACR name
REGISTRY_NAME=$(echo "${RESOURCE_GROUP}" | tr -d '-' | sed 's/rg$/acr/')
# Fallback: if transformation didn't work, use a simple name
if [ -z "${REGISTRY_NAME}" ] || [ ${#REGISTRY_NAME} -lt 5 ]; then
    REGISTRY_NAME="deepragacr"
fi
# Ensure max 50 characters (ACR requirement)
REGISTRY_NAME="${REGISTRY_NAME:0:50}"

echo -e "${RED}Azure Container Apps Cleanup Script${NC}"
echo "=========================================="
echo -e "${YELLOW}This will delete the following resources:${NC}"
echo "  - Container App: ${CONTAINER_APP_NAME}"
echo "  - Container Apps Environment: ${ENVIRONMENT_NAME}"
echo "  - Azure Container Registry: ${REGISTRY_NAME}"
echo "  - Resource Group: ${RESOURCE_GROUP} (optional)"
echo ""

# Check if Azure CLI is installed
if ! command -v az &> /dev/null; then
    echo -e "${RED}Error: Azure CLI is not installed. Please install it first.${NC}"
    exit 1
fi

# Check if logged in
echo -e "${YELLOW}Checking Azure login...${NC}"
if ! az account show &> /dev/null; then
    echo -e "${YELLOW}Not logged in. Please log in...${NC}"
    az login
fi

# Get subscription ID
SUBSCRIPTION_ID=$(az account show --query id -o tsv)
echo -e "${GREEN}Using subscription: ${SUBSCRIPTION_ID}${NC}"
echo ""

# Confirmation prompt
read -p "$(echo -e ${YELLOW}Are you sure you want to delete these resources? [y/N]: ${NC})" -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo -e "${YELLOW}Cleanup cancelled.${NC}"
    exit 0
fi

# Ask about resource group deletion
echo ""
read -p "$(echo -e ${YELLOW}Do you want to delete the entire resource group? This will delete ALL resources in the group. [y/N]: ${NC})" -n 1 -r
echo ""
DELETE_RG=false
if [[ $REPLY =~ ^[Yy]$ ]]; then
    DELETE_RG=true
    echo -e "${RED}WARNING: This will delete ALL resources in the resource group!${NC}"
    read -p "$(echo -e ${RED}Type 'yes' to confirm: ${NC})" -r
    if [[ ! $REPLY == "yes" ]]; then
        echo -e "${YELLOW}Resource group deletion cancelled.${NC}"
        DELETE_RG=false
    fi
fi

echo ""
echo -e "${YELLOW}Starting cleanup...${NC}"
echo ""

# Delete Container App
echo -e "${YELLOW}Deleting Container App: ${CONTAINER_APP_NAME}...${NC}"
if az containerapp show --name "${CONTAINER_APP_NAME}" --resource-group "${RESOURCE_GROUP}" &> /dev/null; then
    az containerapp delete \
        --name "${CONTAINER_APP_NAME}" \
        --resource-group "${RESOURCE_GROUP}" \
        --yes \
        --output none
    echo -e "${GREEN}Container App deleted${NC}"
else
    echo -e "${BLUE}Container App not found (may already be deleted)${NC}"
fi

# Delete Container Apps Environment
echo -e "${YELLOW}Deleting Container Apps Environment: ${ENVIRONMENT_NAME}...${NC}"
if az containerapp env show --name "${ENVIRONMENT_NAME}" --resource-group "${RESOURCE_GROUP}" &> /dev/null; then
    az containerapp env delete \
        --name "${ENVIRONMENT_NAME}" \
        --resource-group "${RESOURCE_GROUP}" \
        --yes \
        --output none
    echo -e "${GREEN}Container Apps Environment deleted${NC}"
else
    echo -e "${BLUE}Container Apps Environment not found (may already be deleted)${NC}"
fi

# Delete Azure Container Registry
echo -e "${YELLOW}Deleting Azure Container Registry: ${REGISTRY_NAME}...${NC}"
if az acr show --name "${REGISTRY_NAME}" --resource-group "${RESOURCE_GROUP}" &> /dev/null; then
    az acr delete \
        --name "${REGISTRY_NAME}" \
        --resource-group "${RESOURCE_GROUP}" \
        --yes \
        --output none
    echo -e "${GREEN}Azure Container Registry deleted${NC}"
else
    echo -e "${BLUE}Azure Container Registry not found (may already be deleted)${NC}"
fi

# Optionally delete the entire resource group
if [ "$DELETE_RG" = true ]; then
    echo ""
    echo -e "${RED}Deleting Resource Group: ${RESOURCE_GROUP}...${NC}"
    if az group show --name "${RESOURCE_GROUP}" &> /dev/null; then
        az group delete \
            --name "${RESOURCE_GROUP}" \
            --yes \
            --no-wait \
            --output none
        echo -e "${GREEN}Resource Group deletion initiated${NC}"
        echo -e "${YELLOW}Note: Resource group deletion may take a few minutes to complete.${NC}"
        echo -e "${YELLOW}You can check status with: az group show --name ${RESOURCE_GROUP}${NC}"
    else
        echo -e "${BLUE}Resource Group not found (may already be deleted)${NC}"
    fi
else
    echo ""
    echo -e "${YELLOW}Resource Group '${RESOURCE_GROUP}' was NOT deleted.${NC}"
    echo -e "${YELLOW}To delete it manually, run:${NC}"
    echo -e "${YELLOW}  az group delete --name ${RESOURCE_GROUP} --yes${NC}"
fi

echo ""
echo -e "${GREEN}=========================================="
echo -e "Cleanup completed!${NC}"
echo -e "${GREEN}=========================================="
echo ""

# List remaining resources in the resource group (if not deleted)
if [ "$DELETE_RG" = false ]; then
    echo -e "${YELLOW}Remaining resources in resource group '${RESOURCE_GROUP}':${NC}"
    RESOURCES=$(az resource list --resource-group "${RESOURCE_GROUP}" --query "[].{Name:name, Type:type}" -o table 2>/dev/null || echo "")
    if [ -z "$RESOURCES" ] || [ "$RESOURCES" = "Name    Type" ] || [ "$RESOURCES" = "Name    Type\n---    ----" ]; then
        echo -e "${GREEN}  No resources remaining${NC}"
    else
        echo "$RESOURCES"
    fi
fi

echo ""

