# Native LMLM checkpoint deployment

This path deploys a native LMLM checkpoint archive from S3 using an inference container supplied by the LMLM build pipeline. It is deliberately separate from AWS Marketplace deployment:

- Marketplace models use PrimaryContainer.ModelPackageName.
- Native LMLM models use PrimaryContainer.Image plus PrimaryContainer.ModelDataUrl.

## Artifact contract

Package a model release as a SageMaker-compatible .tar.gz archive and upload it to a versioned S3 key, for example:

s3://lmlm-models/releases/lmlm-<model-version>-<build-id>.tar.gz

The archive is extracted by SageMaker into /opt/ml/model. The inference image must implement the SageMaker inference container contract, load the exact LMLM architecture/configuration and tokenizer/vocabulary associated with the checkpoint, and expose the model prediction handler. This repository does not assume a PyTorch, TensorFlow, ONNX, or custom LMLM checkpoint format.

Keep the model configuration, tokenizer, vocabulary, architecture revision, and checkpoint weights in the same immutable release archive (or use a manifest with immutable object versions). Do not deploy a checkpoint without its matching tokenizer/configuration metadata.

## Build and deploy

Build and publish an inference image to ECR in the same AWS region as the SageMaker endpoint. The image must be compatible with the selected SageMaker GPU instance family and inference AMI.

~~~bash
export AWS_REGION=us-east-1
export SAGEMAKER_EXECUTION_ROLE_ARN=arn:aws:iam::123456789012:role/SageMakerExecutionRole
export LMLM_MODEL_ARTIFACT_S3_URI=s3://lmlm-models/releases/lmlm-v0.1.0-build123.tar.gz
export LMLM_INFERENCE_IMAGE_URI=123456789012.dkr.ecr.us-east-1.amazonaws.com/lmlm-inference:0.1.0

python -m inference_endpoint.native --endpoint-name lmlm-native-v0-1 --dry-run
python -m inference_endpoint.native --endpoint-name lmlm-native-v0-1
~~~

Use --no-wait to return after endpoint creation. Dry-run validates the deployment inputs and prints the SageMaker requests without provisioning resources.

## IAM and network requirements

The SageMaker execution role needs permission to read the model artifact from S3 and pull the inference image from ECR, in addition to SageMaker model/endpoint permissions. The caller needs iam:PassRole. The model is configured with network isolation, so runtime inference must not depend on downloading weights, tokenizer files, Python packages, or other dependencies from the public internet. Bake runtime dependencies into the image and include model assets in the S3 archive.

The endpoint gateway should call SageMaker Runtime using server-side AWS credentials. Do not put AWS credentials in the model container or expose the endpoint directly to untrusted clients.

## Safety and lifecycle

- Endpoint, model, and endpoint-config names are deterministic per deployment.
- Existing models are reused only if both image URI and artifact URI match.
- Existing endpoint configurations must reference the expected model.
- Existing endpoints are not silently updated when they use another endpoint configuration.
- This command does not delete resources. GPU endpoints incur AWS charges while provisioned.
- Use immutable S3 artifact keys and versioned image tags/digests for reproducible releases.

## What remains model-specific

The inference image still needs an implementation of the LMLM runtime: model architecture construction, checkpoint deserialization, tokenizer/vocabulary loading, request schema, batching, generation parameters, and response serialization. Those details must be derived from the actual LMLM checkpoint format and runtime code; they are not guessed by this deployment module.
