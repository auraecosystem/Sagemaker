# LMLM SageMaker Real-Time Inference Endpoint

Deploys a SageMaker Marketplace model package behind a GPU-backed real-time endpoint. This is a deployment primitive for the LMLM inference orchestrator; it does not discover or upload local LMLM checkpoints.

## Requirements

- Python 3.10+, boto3 and botocore.
- AWS account with SageMaker endpoint quota for at least one configured GPU instance type.
- Marketplace subscription and region-specific model package ARN.
- SageMaker execution role with model, endpoint-config and endpoint permissions; caller also needs iam:PassRole.

## Configure and deploy

~~~bash
export AWS_REGION=us-east-1
export SAGEMAKER_EXECUTION_ROLE_ARN=arn:aws:iam::123456789012:role/SageMakerExecutionRole
export MODEL_PACKAGE_ARN=arn:aws:sagemaker:us-east-1:123456789012:model-package/example/1

python -m inference_endpoint.deploy --endpoint-name lmlm-stt-realtime --dry-run
python -m inference_endpoint.deploy --endpoint-name lmlm-stt-realtime
~~~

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

## Native LMLM checkpoints

Native LMLM artifacts use a separate deployment path; they are not Marketplace ModelPackageName values. Package the checkpoint and matching architecture/configuration/tokenizer/vocabulary assets into an immutable .tar.gz artifact in S3, and provide a compatible LMLM inference image in ECR.

See [NATIVE_LMLM.md](NATIVE_LMLM.md) for the artifact contract, IAM requirements, and deployment commands. Deploy with:

~~~bash
export LMLM_MODEL_ARTIFACT_S3_URI=s3://lmlm-models/releases/lmlm-v0.1.0-build123.tar.gz
export LMLM_INFERENCE_IMAGE_URI=123456789012.dkr.ecr.us-east-1.amazonaws.com/lmlm-inference:0.1.0
python -m inference_endpoint.native --endpoint-name lmlm-native-v0-1 --dry-run
python -m inference_endpoint.native --endpoint-name lmlm-native-v0-1
~~~

The inference image must implement the SageMaker inference container contract and load the actual LMLM checkpoint format. This repository does not assume a framework or invent model-specific deserialization logic.
