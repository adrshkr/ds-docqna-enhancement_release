#!/bin/bash

ENV_DIR="config"

echo "📦 Available Environments:"
select ENV_FILE in "$ENV_DIR"/*.env; do
    if [ -n "$ENV_FILE" ]; then
        ENV=$(basename "$ENV_FILE" .env)
        break
    else
        echo "❌ Invalid choice. Please select again."
    fi
done

read -p "🏷️ Enter image tag (press Enter to use default from config): " CUSTOM_TAG
read -p "🔐 Authenticate Docker to ECR? (y/n): " AUTH_CHOICE

# Echo Summary
echo ""
echo "📝 Summary of selected options:"
echo "──────────────────────────────"
echo "🌍 Environment      : $ENV"
echo "🏷️ Image Tag         : ${CUSTOM_TAG:-<default from config>}"
echo "🔐 Authenticate ECR : $AUTH_CHOICE"
echo "──────────────────────────────"
echo ""

# Confirm to proceed
read -p "🚀 Proceed with these settings? (y/n): " CONFIRM
if [[ "$CONFIRM" != "y" && "$CONFIRM" != "Y" ]]; then
  echo "❌ Operation cancelled by user."
  exit 1
fi

# Export values for main script
export SELECTED_ENV_DIR="$ENV_DIR"
export SELECTED_ENV="$ENV"
export SELECTED_TAG="$CUSTOM_TAG"
export SELECTED_AUTH="$AUTH_CHOICE"

# Run main script
./deploy-to-ecr.sh
