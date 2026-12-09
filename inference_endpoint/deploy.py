"""Deploy a Marketplace model package to a SageMaker GPU endpoint."""
from __future__ import annotations
import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Any
import boto3
from botocore.exceptions import ClientError

DEFAULT_INSTANCE_POOLS = (
    ("ml.g7e.2xlarge", 1, 1),
    ("ml.g7e.4xlarge", 1, 2),
    ("ml.g6e.4xlarge", 1, 3),
)
DEFAULT_INFERENCE_AMI = "al2023-ami-sagemaker-inference-gpu-4-1"
NAME_PATTERN = re.compile(r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")

@dataclass(frozen=True)
class InstancePool:
    instance_type: str
    gpu_count: int
    priority: int

    def as_api_dict(self) -> dict[str, Any]:
        return {"InstanceType": self.instance_type, "Priority": self.priority}

@dataclass(frozen=True)
class DeploymentConfig:
    region: str
    endpoint_name: str
    model_package_arn: str
    execution_role_arn: str
    instance_pools: tuple[InstancePool, ...] = tuple(InstancePool(*item) for item in DEFAULT_INSTANCE_POOLS)
    initial_instance_count: int = 1
    inference_ami_version: str = DEFAULT_INFERENCE_AMI
    model_data_download_timeout: int = 1800
    startup_health_check_timeout: int = 3600
    waiter_delay_seconds: int = 30
    waiter_max_attempts: int = 120

    @property
    def model_name(self) -> str:
        return self.endpoint_name

    @property
    def endpoint_config_name(self) -> str:
        return self.endpoint_name

    def validate(self) -> None:
        for label, value in (("endpoint name", self.endpoint_name), ("model name", self.model_name), ("endpoint config name", self.endpoint_config_name)):
            if not NAME_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid SageMaker {label}: {value!r}")
        if not self.region:
            raise ValueError("AWS region is required")
        if not self.model_package_arn.startswith(f"arn:aws:sagemaker:{self.region}:") or ":model-package/" not in self.model_package_arn:
            raise ValueError("Model package ARN must be a SageMaker model-package ARN in the configured region")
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

def _not_found(error: ClientError) -> bool:
    return error.response.get("Error", {}).get("Code", "") in {"ValidationException", "ResourceNotFound", "ResourceNotFoundException"}

def _describe_or_none(client: Any, method: str, name: str, key: str) -> dict | None:
    try:
        return getattr(client, method)(**{key: name})
    except ClientError as exc:
        if _not_found(exc):
            return None
        raise

def build_endpoint_config(config: DeploymentConfig) -> dict[str, Any]:
    config.validate()
    return {
        "EndpointConfigName": config.endpoint_config_name,
        "ProductionVariants": [{
            "VariantName": "primary",
            "ModelName": config.model_name,
            "InitialInstanceCount": config.initial_instance_count,
            "InstancePools": [pool.as_api_dict() for pool in sorted(config.instance_pools, key=lambda item: item.priority)],
            "InferenceAmiVersion": config.inference_ami_version,
            "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
            "ModelDataDownloadTimeoutInSeconds": config.model_data_download_timeout,
            "ContainerStartupHealthCheckTimeoutInSeconds": config.startup_health_check_timeout,
        }],
        "Tags": [{"Key": "Project", "Value": "LMLM"}, {"Key": "ManagedBy", "Value": "auraecosystem-sagemaker"}],
    }

def deploy(config: DeploymentConfig, *, wait: bool = True, dry_run: bool = False) -> dict[str, Any]:
    config.validate()
    model_request = {
        "ModelName": config.model_name,
        "PrimaryContainer": {"ModelPackageName": config.model_package_arn},
        "ExecutionRoleArn": config.execution_role_arn,
        "EnableNetworkIsolation": True,
        "Tags": [{"Key": "Project", "Value": "LMLM"}, {"Key": "ManagedBy", "Value": "auraecosystem-sagemaker"}],
    }
    endpoint_config_request = build_endpoint_config(config)
    endpoint_request = {"EndpointName": config.endpoint_name, "EndpointConfigName": config.endpoint_config_name}
    if dry_run:
        return {"dry_run": True, "create_model": model_request, "create_endpoint_config": endpoint_config_request, "create_endpoint": endpoint_request}

    sm = boto3.client("sagemaker", region_name=config.region)
    existing_model = _describe_or_none(sm, "describe_model", config.model_name, "ModelName")
    if existing_model:
        if existing_model.get("PrimaryContainer", {}).get("ModelPackageName") != config.model_package_arn:
            raise RuntimeError(f"Model {config.model_name!r} exists with a different package ARN; choose a new endpoint name.")
    else:
        sm.create_model(**model_request)

    existing_config = _describe_or_none(sm, "describe_endpoint_config", config.endpoint_config_name, "EndpointConfigName")
    if not existing_config:
        sm.create_endpoint_config(**endpoint_config_request)

    existing_endpoint = _describe_or_none(sm, "describe_endpoint", config.endpoint_name, "EndpointName")
    if not existing_endpoint:
        sm.create_endpoint(**endpoint_request, Tags=[{"Key": "Project", "Value": "LMLM"}])
    result = {
        "endpoint_name": config.endpoint_name,
        "model_name": config.model_name,
        "endpoint_config_name": config.endpoint_config_name,
        "status": existing_endpoint.get("EndpointStatus", "Unknown") if existing_endpoint else "Creating",
        "created": not bool(existing_endpoint),
    }
    if wait:
        sm.get_waiter("endpoint_in_service").wait(
            EndpointName=config.endpoint_name,
            WaiterConfig={"Delay": config.waiter_delay_seconds, "MaxAttempts": config.waiter_max_attempts},
        )
        description = sm.describe_endpoint(EndpointName=config.endpoint_name)
        result["status"] = description.get("EndpointStatus", "Unknown")
        result["endpoint_arn"] = description.get("EndpointArn")
    return result

def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy an LMLM SageMaker real-time inference endpoint")
    parser.add_argument("--endpoint-name", default="lmlm-stt-realtime")
    parser.add_argument("--region", default=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION"))
    parser.add_argument("--model-package-arn", default=os.getenv("MODEL_PACKAGE_ARN"))
    parser.add_argument("--execution-role-arn", default=os.getenv("SAGEMAKER_EXECUTION_ROLE_ARN"))
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.region or not args.model_package_arn or not args.execution_role_arn:
        parser.error("Set AWS_REGION, MODEL_PACKAGE_ARN and SAGEMAKER_EXECUTION_ROLE_ARN or pass the corresponding options.")
    config = DeploymentConfig(args.region, args.endpoint_name, args.model_package_arn, args.execution_role_arn)
    print(json.dumps(deploy(config, wait=not args.no_wait, dry_run=args.dry_run), indent=2, default=str))

if __name__ == "__main__":
    main()
