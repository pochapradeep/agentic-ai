# Environment Variable Setup Guide

## Azure OpenAI Configuration

### Issue: "no matches found" Error

If you're getting a "no matches found" error when setting `AZURE_OPENAI_ENDPOINT`, it's because the shell is interpreting special characters (`?`, `&`) in the URL as glob patterns.

### Solution 1: Use Quotes (Recommended)

Always quote URLs when setting environment variables in the shell:

```bash
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
```

### Solution 2: Use a .env File (Best Practice)

Create a `.env` file in the project root:

```env
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2025-01-01-preview
AZURE_OPENAI_DEPLOYMENT_NAME=your-deployment-name
```

The `.env` file is automatically loaded by the application.

## Correct Endpoint Format

**IMPORTANT**: The `AZURE_OPENAI_ENDPOINT` should be the **BASE URL** only, not the full API path.

### ✅ Correct Format:
```bash
export AZURE_OPENAI_ENDPOINT="https://manju-mh8ukqqk-eastus2.cognitiveservices.azure.com/"
```

### ❌ Incorrect Format:
```bash
# DON'T include the full API path
export AZURE_OPENAI_ENDPOINT="https://manju-mh8ukqqk-eastus2.cognitiveservices.azure.com/openai/deployments/text-embedding-3-small/embeddings?api-version=2023-05-15"
```

## For Your Specific Case

Based on your endpoint URL:
```
https://manju-mh8ukqqk-eastus2.cognitiveservices.azure.com/openai/deployments/text-embedding-3-small/embeddings?api-version=2023-05-15
```

You should set:

```bash
# Base endpoint (without /deployments/...)
export AZURE_OPENAI_ENDPOINT="https://manju-mh8ukqqk-eastus2.cognitiveservices.azure.com/"

# Deployment name (extracted from the URL)
export AZURE_OPENAI_DEPLOYMENT_NAME="text-embedding-3-small"

# API version (extracted from the URL, or use default)
export AZURE_OPENAI_API_VERSION="2023-05-15"
# OR use the default:
# export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
```

## Complete Example

```bash
# Set all required variables
export AZURE_OPENAI_API_KEY="your-actual-api-key"
export AZURE_OPENAI_ENDPOINT="https://manju-mh8ukqqk-eastus2.cognitiveservices.azure.com/"
export AZURE_OPENAI_DEPLOYMENT_NAME="text-embedding-3-small"
export AZURE_OPENAI_API_VERSION="2023-05-15"

# Verify they're set correctly
echo $AZURE_OPENAI_ENDPOINT
```

## Using .env File (Recommended)

Create `.env` file:

```env
AZURE_OPENAI_API_KEY=your-actual-api-key
AZURE_OPENAI_ENDPOINT=https://manju-mh8ukqqk-eastus2.cognitiveservices.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=text-embedding-3-small
AZURE_OPENAI_API_VERSION=2023-05-15
```

The application will automatically load these from the `.env` file.

## Troubleshooting

1. **"no matches found" error**: Always quote URLs with special characters
2. **Wrong endpoint format**: Use base URL only, not the full API path
3. **Missing variables**: Check that all required variables are set
4. **Verify setup**: Run `python -c "from src.config import get_config; print(get_config())"` to see loaded config



