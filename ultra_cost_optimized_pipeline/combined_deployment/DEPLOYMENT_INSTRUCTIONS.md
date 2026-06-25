# Deploy to Existing RunPod Pod

## Prerequisites
- RunPod pod ID (set via `RUNPOD_POD_ID` env var or replace placeholders below)
- SSH key (~/.ssh/id_ed25519)
- RunPod API key (set via `RUNPOD_API_KEY` env var)

## Files Created
- handler.py: Combined Qwen3 + Visual Parsing handler
- requirements.txt: All dependencies
- setup.sh: Installation script

## Deployment Steps

### 1. Upload Files to Pod
```bash
# Replace YOUR_POD_IP and YOUR_POD_ID with your actual values
POD_IP="your-pod-ip"
POD_ID="${RUNPOD_POD_ID:-your-pod-id}"
PORT=52702

scp -P $PORT -i ~/.ssh/id_ed25519 combined_deployment/handler.py root@$POD_IP:/workspace/
scp -P $PORT -i ~/.ssh/id_ed25519 combined_deployment/requirements.txt root@$POD_IP:/workspace/
scp -P $PORT -i ~/.ssh/id_ed25519 combined_deployment/setup.sh root@$POD_IP:/workspace/
```

### 2. Setup and Start Service
```bash
POD_IP="your-pod-ip"
ssh root@$POD_IP -p 52702 -i ~/.ssh/id_ed25519 "cd /workspace && chmod +x setup.sh && ./setup.sh"
```

### 3. Get Pod URL
The pod will be available at: https://${RUNPOD_ENDPOINT:-your-pod-id-8000.proxy.runpod.net}

### 4. Test Endpoints
```bash
# Replace with your actual endpoint
ENDPOINT="${RUNPOD_ENDPOINT:-https://your-pod-id-8000.proxy.runpod.net}"

# Qwen3 LLM Test
curl -X POST $ENDPOINT/runsync \
  -H "Content-Type: application/json" \
  -d '{"input": {"service": "qwen3_llm", "text": "Analyze this document chunk", "thinking_mode": true}}'

# Visual Parsing Test
curl -X POST $ENDPOINT/runsync \
  -H "Content-Type: application/json" \
  -d '{"input": {"service": "visual_parsing", "image": "base64_image_data", "type": "ocr"}}'
```

### 5. Update Local Configuration
Edit config/runpod_endpoints.yaml:
```yaml
endpoints:
  combined_service: "${RUNPOD_ENDPOINT:-https://your-pod-id-8000.proxy.runpod.net}"
  
api_key: "${RUNPOD_API_KEY}"
```
