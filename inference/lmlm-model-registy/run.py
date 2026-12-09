import boto3

REGION = "us-east-1"

sm = boto3.client("sagemaker", region_name=REGION)

def discover_lmlm_models():
    discovered = []

    groups = sm.get_paginator(
        "list_model_package_groups"
    )

    for page in groups.paginate():
        for group in page["ModelPackageGroupSummaryList"]:
            group_name = group["ModelPackageGroupName"]

            if not group_name.lower().startswith("lmlm"):
                continue

            packages = sm.get_paginator(
                "list_model_packages"
            )

            for package_page in packages.paginate(
                ModelPackageGroupName=group_name,
                ModelApprovalStatus="Approved"
            ):
                for package in package_page[
                    "ModelPackageSummaryList"
                ]:
                    discovered.append({
                        "group": group_name,
                        "arn": package["ModelPackageArn"],
                        "version": package["ModelPackageVersion"],
                        "status": package["ModelApprovalStatus"]
                    })

    return discovered


if __name__ == "__main__":
    models = discover_lmlm_models()

    print(f"Discovered {len(models)} LMLM models")

    for model in models:
        print(model)
