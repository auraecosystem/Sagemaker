import boto3

s3 = boto3.client("s3")

def upload_model(
    local_file,
    bucket,
    model_id,
    filename
):
    s3.upload_file(
        local_file,
        bucket,
        f"models/{model_id}/{filename}"
    )

    return f"s3://{bucket}/models/{model_id}/{filename}"
