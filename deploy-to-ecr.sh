#!/bin/bash

set -e

# ------------------------------
# Validate Inputs from Environment
# ------------------------------
if [ -z "$SELECTED_ENV" ]; then
  echo "❌ SELECTED_ENV is not set. Please run get_input.sh"
  exit 1
fi

CONFIG_FILE="${SELECTED_ENV_DIR}/${SELECTED_ENV}.env"

if [ ! -f "$CONFIG_FILE" ]; then
  echo "❌ Config file $CONFIG_FILE does not exist!"
  exit 1
fi

# Load env config
echo "🔧 Loading configuration from $CONFIG_FILE"
source "$CONFIG_FILE"

# Final image tag
FINAL_TAG=${SELECTED_TAG:-$IMAGE_TAG}
IMAGE_URI="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${ECR_REPO}:${FINAL_TAG}"

echo "Image URI - $IMAGE_URI"

# Authenticate if user chose yes
if [[ "$SELECTED_AUTH" == "y" || "$SELECTED_AUTH" == "Y" ]]; then
  echo "🔐 Logging into AWS ECR..."

  if [ -n "$AWS_PROFILE" ]; then
    # Use named profile
    aws ecr get-login-password --region "$AWS_REGION" --profile "$AWS_PROFILE" | \
      docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
  else
    # Use default profile
    aws ecr get-login-password --region "$AWS_REGION" | \
      docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
  fi

else
  echo "⚠️ Skipping Docker authentication. Make sure you are already logged in."
fi

# Build, tag, and push
echo "🐳 Building Docker image..."
docker build -t "${IMAGE_NAME}:${FINAL_TAG}" "$DOCKERFILE_PATH"

echo "🏷️ Tagging Docker image as $IMAGE_URI"
docker tag "${IMAGE_NAME}:${FINAL_TAG}" "$IMAGE_URI"

echo "🚀 Pushing Docker image to ECR..."
docker push "$IMAGE_URI"

echo "✅ Image pushed successfully: $IMAGE_URI"
