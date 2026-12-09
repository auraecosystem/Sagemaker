import unittest

from inference_endpoint.native import (
    NativeDeploymentConfig,
    build_endpoint_config,
    build_model_request,
)


class NativeDeploymentConfigTests(unittest.TestCase):
    def config(self, **overrides):
        values = {
            "region": "us-east-1",
            "endpoint_name": "lmlm-native",
            "model_artifact_s3_uri": "s3://lmlm-models/releases/model.tar.gz",
            "inference_image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/lmlm-inference:1.0.0",
            "execution_role_arn": "arn:aws:iam::123456789012:role/SageMakerExecutionRole",
        }
        values.update(overrides)
        return NativeDeploymentConfig(**values)

    def test_model_uses_native_artifact_not_marketplace_package(self):
        request = build_model_request(self.config())
        container = request["PrimaryContainer"]
        self.assertEqual(container["ModelDataUrl"], "s3://lmlm-models/releases/model.tar.gz")
        self.assertNotIn("ModelPackageName", container)
        self.assertTrue(request["EnableNetworkIsolation"])

    def test_endpoint_variant_references_native_model(self):
        variant = build_endpoint_config(self.config())["ProductionVariants"][0]
        self.assertEqual(variant["ModelName"], "lmlm-native-model")
        self.assertEqual([p["Priority"] for p in variant["InstancePools"]], [1, 2, 3])

    def test_rejects_non_tar_gz_artifact(self):
        with self.assertRaisesRegex(ValueError, r"S3 URI ending in .tar.gz"):
            build_model_request(self.config(model_artifact_s3_uri="s3://lmlm-models/model.pt"))

    def test_rejects_image_from_another_region(self):
        image = "123456789012.dkr.ecr.eu-west-1.amazonaws.com/lmlm-inference:1.0.0"
        with self.assertRaisesRegex(ValueError, "ECR region"):
            build_model_request(self.config(inference_image_uri=image))

    def test_rejects_invalid_environment_key(self):
        with self.assertRaisesRegex(ValueError, "environment variable name"):
            build_model_request(self.config(environment={"BAD-KEY": "x"}))


if __name__ == "__main__":
    unittest.main()
