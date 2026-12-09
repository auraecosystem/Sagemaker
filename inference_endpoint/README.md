# LMLM SageMaker Real-Time Inference Endpoint

Deploys a SageMaker Marketplace model package behind a GPU-backed real-time endpoint. This is a deployment primitive for the LMLM inference orchestrator; it does not discover or upload local LMLM checkpoints.

## Requirements

- Python 3.10+, boto3 and botocore.
- AWS account with SageMaker endpoint quota for at least one configured GPU instance type.
- Marketplace subscription and region-specific model package ARN.
- SageMaker execution role with model, endpoint-config and endpoint permissions; caller also needs iam:PassRole.

## Configure and deploy

```bash
export AWS_REGION=us-east-1
export SAGEMAKER_EXECUTION_ROLE_ARN=arn:aws:iam::123456789012:role/SageMakerExecutionRole
export MODEL_PACKAGE_ARN=arn:aws:sagemaker:us-east-1:123456789012:model-package/example/1

python -m inference_endpoint.deploy --endpoint-name lmlm-stt-realtime --dry-run
python -m inference_endpoint.deploy --endpoint-name lmlm-stt-realtime
```

Use --no-wait to return after endpoint creation. By default, the command waits for the endpoint to reach InService.

## GPU instance pools

The ordered defaults are ml.g7e.2xlarge (priority 1), ml.g7e.4xlarge (priority 2), and ml.g6e.4xlarge (priority 3). Each is declared as a one-GPU pool. The module validates that every pool has the same GPU count. Confirm regional availability and service quotas before deploying.

The production variant uses al2023-ami-sagemaker-inference-gpu-4-1, a 1,800-second model download timeout, a 3,600-second startup health-check timeout, and LEAST_OUTSTANDING_REQUESTS routing.

## Marketplace network isolation

The model is created with EnableNetworkIsolation=True. The model container cannot make inbound or outbound network calls. Client connectivity belongs in a separate private gateway that invokes SageMaker Runtime with server-side AWS credentials.

## Resource safety

- Reuses an existing model only when it references the same package ARN.
- Reuses existing endpoint configurations and endpoints; it does not update or delete them.
- Refuses to silently replace a model that points to a different package.
- --dry-run prints the AWS request payloads without provisioning resources.
- Provisioning incurs AWS charges once capacity is allocated.

## Local LMLM checkpoints

A local LMLM checkpoint is not a Marketplace ModelPackageName. It requires a compatible SageMaker inference container, model artifacts in S3, and a separate CreateModel path using ModelDataUrl or ModelDataSource. Keep those package types distinct in the model registry.
