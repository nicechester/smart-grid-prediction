#!/bin/bash
# Deploy Smart Grid Scheduler (Cloud Run Jobs + Cloud Scheduler)
# Handles periodic data collection and model fine-tuning

set -e

echo "========================================"
echo "Smart Grid ML - Scheduler Deployment"
echo "Cloud Run Jobs + Cloud Scheduler"
echo "========================================"
echo ""

# Load config
if [ -f ".gcp-config" ]; then
    source .gcp-config
    echo "✓ Configuration loaded from .gcp-config"
else
    echo "❌ Error: .gcp-config file not found!"
    exit 1
fi

# Job names
DOWNLOAD_JOB="${SERVICE_NAME}-daily-download"
FINETUNE_JOB="${SERVICE_NAME}-weekly-finetune"
IMAGE_NAME="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"

# Service account for Cloud Scheduler
SA_NAME="${SERVICE_NAME}-scheduler-sa"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

echo ""
echo "Configuration:"
echo "  Project:       ${PROJECT_ID}"
echo "  Region:        ${REGION}"
echo "  Download Job:  ${DOWNLOAD_JOB}"
echo "  Finetune Job:  ${FINETUNE_JOB}"
echo "  Image:         ${IMAGE_NAME}"
echo ""

# Check gcloud
if ! command -v gcloud &> /dev/null; then
    echo "❌ Error: gcloud CLI not installed"
    exit 1
fi

# Set project
gcloud config set project ${PROJECT_ID}

# Enable APIs
echo "Enabling required APIs..."
gcloud services enable run.googleapis.com --quiet 2>/dev/null || true
gcloud services enable cloudscheduler.googleapis.com --quiet 2>/dev/null || true
echo "✓ APIs enabled"
echo ""

# Create service account (if not exists)
echo "Setting up service account..."
if ! gcloud iam service-accounts describe ${SA_EMAIL} &>/dev/null 2>&1; then
    gcloud iam service-accounts create ${SA_NAME} \
        --display-name="Smart Grid Scheduler SA"
    echo "✓ Service account created"
else
    echo "✓ Service account already exists"
fi

# Grant permissions to invoke Cloud Run Jobs
gcloud projects add-iam-policy-binding ${PROJECT_ID} \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="roles/run.invoker" \
    --quiet 2>/dev/null || true

echo "✓ Permissions configured"
echo ""

# Ensure image exists (reuse app image)
echo "Checking Docker image..."
if ! gcloud container images describe ${IMAGE_NAME} &>/dev/null 2>&1; then
    echo "Image not found in GCR. Building and pushing..."
    docker build --platform linux/amd64 -f Dockerfile.cloudrun -t ${IMAGE_NAME} .
    gcloud auth configure-docker --quiet
    docker push ${IMAGE_NAME}
    echo "✓ Image pushed"
else
    echo "✓ Image exists in GCR"
fi
echo ""

# ============================================
# Create Cloud Run Jobs
# ============================================

echo "Creating Cloud Run Jobs..."

# Daily download job
gcloud run jobs create ${DOWNLOAD_JOB} \
    --image ${IMAGE_NAME} \
    --region ${REGION} \
    --memory 2Gi \
    --cpu 1 \
    --task-timeout 30m \
    --max-retries 1 \
    --command "python" \
    --args "-u,src/finetune_geo.py,--data,/app/data/downloads/incremental/finetune_training.pkl,--epochs,0" \
    --set-env-vars="JOB_TYPE=download" \
    --quiet 2>/dev/null || \
gcloud run jobs update ${DOWNLOAD_JOB} \
    --image ${IMAGE_NAME} \
    --region ${REGION} \
    --memory 2Gi \
    --task-timeout 30m \
    --set-env-vars="JOB_TYPE=download" \
    --quiet

echo "✓ Download job ready"

# Weekly finetune job
gcloud run jobs create ${FINETUNE_JOB} \
    --image ${IMAGE_NAME} \
    --region ${REGION} \
    --memory 4Gi \
    --cpu 2 \
    --task-timeout 60m \
    --max-retries 1 \
    --command "python" \
    --args "-u,src/finetune_geo.py,--data,/app/data/downloads/incremental/finetune_training.pkl" \
    --set-env-vars="JOB_TYPE=finetune" \
    --quiet 2>/dev/null || \
gcloud run jobs update ${FINETUNE_JOB} \
    --image ${IMAGE_NAME} \
    --region ${REGION} \
    --memory 4Gi \
    --task-timeout 60m \
    --set-env-vars="JOB_TYPE=finetune" \
    --quiet

echo "✓ Finetune job ready"
echo ""

# ============================================
# Create Cloud Scheduler triggers
# ============================================

echo "Creating Cloud Scheduler triggers..."

JOBS_API="https://${REGION}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/${PROJECT_ID}/jobs"

# Daily at 3:00 AM PT
gcloud scheduler jobs create http ${DOWNLOAD_JOB}-trigger \
    --location ${REGION} \
    --schedule "0 3 * * *" \
    --time-zone "America/Los_Angeles" \
    --uri "${JOBS_API}/${DOWNLOAD_JOB}:run" \
    --http-method POST \
    --oauth-service-account-email ${SA_EMAIL} \
    --quiet 2>/dev/null || \
gcloud scheduler jobs update http ${DOWNLOAD_JOB}-trigger \
    --location ${REGION} \
    --schedule "0 3 * * *" \
    --uri "${JOBS_API}/${DOWNLOAD_JOB}:run" \
    --quiet

echo "✓ Daily trigger (3:00 AM PT)"

# Weekly Sunday at 4:00 AM PT
gcloud scheduler jobs create http ${FINETUNE_JOB}-trigger \
    --location ${REGION} \
    --schedule "0 4 * * 0" \
    --time-zone "America/Los_Angeles" \
    --uri "${JOBS_API}/${FINETUNE_JOB}:run" \
    --http-method POST \
    --oauth-service-account-email ${SA_EMAIL} \
    --quiet 2>/dev/null || \
gcloud scheduler jobs update http ${FINETUNE_JOB}-trigger \
    --location ${REGION} \
    --schedule "0 4 * * 0" \
    --uri "${JOBS_API}/${FINETUNE_JOB}:run" \
    --quiet

echo "✓ Weekly trigger (Sun 4:00 AM PT)"
echo ""

# ============================================
# Done
# ============================================

echo "========================================"
echo "🎉 Scheduler Deployment Complete!"
echo "========================================"
echo ""
echo "Jobs:"
echo "  ${DOWNLOAD_JOB}  → Daily 3:00 AM PT"
echo "  ${FINETUNE_JOB}  → Sunday 4:00 AM PT"
echo ""
echo "Commands:"
echo ""
echo "  # Manual trigger (test)"
echo "  gcloud run jobs execute ${DOWNLOAD_JOB} --region ${REGION}"
echo "  gcloud run jobs execute ${FINETUNE_JOB} --region ${REGION}"
echo ""
echo "  # View logs"
echo "  gcloud run jobs logs read ${DOWNLOAD_JOB} --region ${REGION}"
echo "  gcloud run jobs logs read ${FINETUNE_JOB} --region ${REGION}"
echo ""
echo "  # List scheduler triggers"
echo "  gcloud scheduler jobs list --location ${REGION}"
echo ""
echo "  # Pause/Resume"
echo "  gcloud scheduler jobs pause ${DOWNLOAD_JOB}-trigger --location ${REGION}"
echo "  gcloud scheduler jobs resume ${DOWNLOAD_JOB}-trigger --location ${REGION}"
echo ""
