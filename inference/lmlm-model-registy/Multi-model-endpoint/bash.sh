export AWS_REGION=us-east-1
export SAGEMAKER_EXECUTION_ROLE_ARN="YOUR_ROLE_ARN"
export MODEL_PACKAGE_ARN="YOUR_MODEL_PACKAGE_ARN"

python -m inference_endpoint.deploy \
  --endpoint-name lmlm-stt-realtime \
  --
