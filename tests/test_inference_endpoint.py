import unittest
from inference_endpoint.deploy import DeploymentConfig, InstancePool, build_endpoint_config

class DeploymentConfigTests(unittest.TestCase):
    def config(self, **overrides):
        values = {
            "region": "us-east-1",
            "endpoint_name": "lmlm-stt-realtime",
            "model_package_arn": "arn:aws:sagemaker:us-east-1:123456789012:model-package/example/1",
            "execution_role_arn": "arn:aws:iam::123456789012:role/SageMakerExecutionRole",
        }
        values.update(overrides)
        return DeploymentConfig(**values)

    def test_builds_gpu_endpoint_config(self):
        variant = build_endpoint_config(self.config())["ProductionVariants"][0]
        self.assertEqual(variant["InferenceAmiVersion"], "al2023-ami-sagemaker-inference-gpu-4-1")
        self.assertEqual(variant["RoutingConfig"]["RoutingStrategy"], "LEAST_OUTSTANDING_REQUESTS")
        self.assertEqual([p["Priority"] for p in variant["InstancePools"]], [1, 2, 3])

    def test_rejects_mixed_gpu_counts(self):
        config = self.config(instance_pools=(InstancePool("ml.g7e.2xlarge", 1, 1), InstancePool("ml.g7e.12xlarge", 2, 2)))
        with self.assertRaisesRegex(ValueError, "same positive GPU count"):
            config.validate()

    def test_rejects_cross_region_package(self):
        config = self.config(model_package_arn="arn:aws:sagemaker:eu-west-1:123456789012:model-package/example/1")
        with self.assertRaisesRegex(ValueError, "configured region"):
            config.validate()

    def test_rejects_invalid_name(self):
        with self.assertRaisesRegex(ValueError, "Invalid SageMaker"):
            build_endpoint_config(self.config(endpoint_name="bad endpoint name"))

if __name__ == "__main__":
    unittest.main()
