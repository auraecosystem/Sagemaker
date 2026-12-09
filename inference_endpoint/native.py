"""Deploy native LMLM model artifacts from S3 to SageMaker.

This path is intentionally separate from Marketplace ModelPackageName deployment.
The supplied inference image must implement the SageMaker inference container
contract and know how to load the model artifact placed in /opt/ml/model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import boto3
from botocore.exceptions import ClientError

from .deploy import DEFAULT_INFERENCE_AMI, DEFAULT_INSTANCE_POOLS, InstancePool

NAME_PATTERN = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")
S3_TARBALL_PATTERN = re.compile(r"^s3://[^/]+/.+\.tar\.gz$")
IMAGE_PATTERN = re.compile(
    r"^(?P<account>\d{12})\.dkr\.ecr\.(?P<region>[a-z0-9-]+)\.amazonaws\.com(?:\.cn)?/.+"
)


@dataclass(frozen=True)
class NativeDeploymentConfig:
    region: str
    endpoint_name: str
    model_artifact_s3_uri: str
    inference_image_uri: str
    execution_role_arn: str
    instance_pools: tuple[InstancePool, ...] = tuple(
        InstancePool(*item) for item in DEFAULT_INSTANCE_POOLS
    )
    environment: dict[str, str] = field(default_factory=dict)
    initial_instance_count: int = 1
    inference_ami_version: str = DEFAULT_INFERENCE_AMI
    model_data_download_timeout: int = 1800
    startup_health_check_timeout: int = 3600
    waiter_delay_seconds: int = 30
    waiter_max_attempts: int = 120

    @property
    def model_name(self) -> str:
        return self.endpoint_name + "-model"

    @property
    def endpoint_config_name(self) -> str:
        return self.endpoint_name + "-config"

    def validate(self) -> None:
        for label, value in (
            ("endpoint name", self.endpoint_name),
            ("model name", self.model_name),
            ("endpoint config name", self.endpoint_config_name),
        ):
            if not NAME_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid SageMaker {label}: {value!r}")
        if not self.region:
            raise ValueError("AWS region is required")
        if not S3_TARBALL_PATTERN.fullmatch(self.model_artifact_s3_uri):
            raise ValueError("Model artifact must be an S3 URI ending in .tar.gz")
        image_match = IMAGE_PATTERN.match(self.inference_image_uri)
        if not image_match:
            raise ValueError("Inference image must use an AWS ECR registry URI")
        if image_match.group("region") != self.region:
            raise ValueError("Inference image ECR region must match the deployment region")
        if not self.execution_role_arn.startswith("arn:aws:iam::") or ":role/" not in self.execution_role_arn:
            raise ValueError("A valid IAM execution role ARN is required")
        if not self.instance_pools:
            raise ValueError("At least one GPU instance pool is required")
        gpu_counts = {pool.gpu_count for pool in self.instance_pools}
        if 0 in gpu_counts or len(gpu_counts) != 1:
            raise ValueError("All instance pools must declare the same positive GPU count")
        if len({pool.instance_type for pool in self.instance_pools}) != len(self.instance_pools):
            raise ValueError("Instance pool types must be unique")
        if len({pool.priority for pool in self.instance_pools}) != len(self.instance_pools):
            raise ValueError("Instance pool priorities must be unique")
        if self.initial_instance_count < 1:
            raise ValueError("initial_instance_count must be at least 1")
        for key, value in self.environment.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"Invalid container environment variable name: {key!r}")
            if not isinstance(value, str):
                raise ValueError(f"Container environment value for {key!r} must be a string")


def build_model_request(config: NativeDeploymentConfig) -> dict[str, Any]:
    config.validate()
    return {
        "ModelName": config.model_name,
        "PrimaryContainer": {
            "Image": config.inference_image_uri,
            "ModelDataUrl": config.model_artifact_s3_uri,
            "Environment": dict(config.environment),
        },
        "ExecutionRoleArn": config.execution_role_arn,
        "EnableNetworkIsolation": True,
        "Tags": [
            {"Key": "Project", "Value": "LMLM"},
            {"Key": "ArtifactType", "Value": "native-checkpoint"},
            {"Key": "ManagedBy", "Value": "auraecosystem-sagemaker"},
        ],
    }


def build_endpoint_config(config: NativeDeploymentConfig) -> dict[str, Any]:
    config.validate()
    return {
        "EndpointConfigName": config.endpoint_config_name,
        "ProductionVariants": [{
            "VariantName": "primary",
            "ModelName": config.model_name,
            "InitialInstanceCount": config.initial_instance_count,
            "InstancePools": [
                pool.as_api_dict()
                for pool in sorted(config.instance_pools, key=lambda item: item.priority)
            ],
            "InferenceAmiVersion": config.inference_ami_version,
            "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
            "ModelDataDownloadTimeoutInSeconds": config.model_data_download_timeout,
            "ContainerStartupHealthCheckTimeoutInSeconds": config.startup_health_check_timeout,
        }],
        "Tags": [
            {"Key": "Project", "Value": "LMLM"},
            {"Key": "ArtifactType", "Value": "native-checkpoint"},
        ],
    }


def _is_missing_resource(error: ClientError) -> bool:
    code = error.response.get("Error", {}).get("Code", "")
    message = error.response.get("Error", {}).get("Message", "").lower()
    if code in {"ResourceNotFound", "ResourceNotFoundException"}:
        return True
    return code == "ValidationException" and any(
        marker in message for marker in ("not found", "does not exist", "could not find")
    )


def _describe_or_none(client: Any, method: str, name: str, key: str) -> dict | None:
    try:
        return getattr(client, method)(**{key: name})
    except ClientError as exc:
        if _is_missing_resource(exc):
            return None
        raise


def deploy_native(
    config: NativeDeploymentConfig, *, wait: bool = True, dry_run: bool = False
) -> dict[str, Any]:
    model_request = build_model_request(config)
    endpoint_config_request = build_endpoint_config(config)
    endpoint_request = {
        "EndpointName": config.endpoint_name,
        "EndpointConfigName": config.endpoint_config_name,
    }
    if dry_run:
        return {
            "dry_run": True,
            "create_model": model_request,
            "create_endpoint_config": endpoint_config_request,
            "create_endpoint": endpoint_request,
        }

    sm = boto3.client("sagemaker", region_name=config.region)
    model = _describe_or_none(sm, "describe_model", config.model_name, "ModelName")
    if model:
        container = model.get("PrimaryContainer", {})
        if (
            container.get("Image") != config.inference_image_uri
            or container.get("ModelDataUrl") != config.model_artifact_s3_uri
        ):
            raise RuntimeError(
                f"Model {config.model_name!r} exists with different image or artifact; "
                "choose a new endpoint name."
            )
    else:
        sm.create_model(**model_request)

    endpoint_config = _describe_or_none(
        sm, "describe_endpoint_config", config.endpoint_config_name, "EndpointConfigName"
    )
    if endpoint_config:
        variants = endpoint_config.get("ProductionVariants", [])
        if not any(v.get("ModelName") == config.model_name for v in variants):
            raise RuntimeError(
                f"Endpoint config {config.endpoint_config_name!r} exists but does not "
                "reference the expected native model."
            )
    else:
        sm.create_endpoint_config(**endpoint_config_request)

    endpoint = _describe_or_none(sm, "describe_endpoint", config.endpoint_name, "EndpointName")
    if endpoint:
        if endpoint.get("EndpointConfigName") != config.endpoint_config_name:
            raise RuntimeError(
                f"Endpoint {config.endpoint_name!r} already uses a different endpoint config; "
                "this command will not update it."
            )
    else:
        sm.create_endpoint(**endpoint_request, Tags=[{"Key": "Project", "Value": "LMLM"}])

    result = {
        "endpoint_name": config.endpoint_name,
        "model_name": config.model_name,
        "endpoint_config_name": config.endpoint_config_name,
        "status": endpoint.get("EndpointStatus", "Unknown") if endpoint else "Creating",
        "created": not bool(endpoint),
        "artifact_type": "native-checkpoint",
    }
    if wait:
        sm.get_waiter("endpoint_in_service").wait(
            EndpointName=config.endpoint_name,
            WaiterConfig={
                "Delay": config.waiter_delay_seconds,
                "MaxAttempts": config.waiter_max_attempts,
            },
        )
        description = sm.describe_endpoint(EndpointName=config.endpoint_name)
        result["status"] = description.get("EndpointStatus", "Unknown")
        result["endpoint_arn"] = description.get("EndpointArn")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deploy a native LMLM checkpoint artifact to SageMaker"
    )
    parser.add_argument("--endpoint-name", default="lmlm-native")
    parser.add_argument("--region", default=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"))
    parser.add_argument("--artifact-s3-uri", default=os.getenv("LMLM_MODEL_ARTIFACT_S3_URI"))
    parser.add_argument("--image-uri", default=os.getenv("LMLM_INFERENCE_IMAGE_URI"))
    parser.add_argument("--execution-role-arn", default=os.getenv("SAGEMAKER_EXECUTION_ROLE_ARN"))
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not all((args.region, args.artifact_s3_uri, args.image_uri, args.execution_role_arn)):
        parser.error(
            "Set AWS_REGION, LMLM_MODEL_ARTIFACT_S3_URI, LMLM_INFERENCE_IMAGE_URI "
            "and SAGEMAKER_EXECUTION_ROLE_ARN or pass the corresponding options."
        )
    config = NativeDeploymentConfig(
        region=args.region,
        endpoint_name=args.endpoint_name,
        model_artifact_s3_uri=args.artifact_s3_uri,
        inference_image_uri=args.image_uri,
        execution_role_arn=args.execution_role_arn,
    )
    print(json.dumps(deploy_native(config, wait=not args.no_wait, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
