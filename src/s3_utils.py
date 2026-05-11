"""Утилиты работы с MinIO (S3-совместимое хранилище)."""
import os
from pathlib import Path

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError


def get_s3_client():
    return boto3.client(
        's3',
        endpoint_url=os.environ.get('S3_ENDPOINT_URL', 'http://localhost:9100'),
        aws_access_key_id=os.environ.get('AWS_ACCESS_KEY_ID', 'minioadmin'),
        aws_secret_access_key=os.environ.get('AWS_SECRET_ACCESS_KEY', 'minioadmin'),
        region_name=os.environ.get('AWS_DEFAULT_REGION', 'us-east-1'),
        config=Config(signature_version='s3v4'),
    )


def ensure_bucket(bucket: str) -> None:
    s3 = get_s3_client()
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as e:
        code = e.response['Error']['Code']
        if code in ('404', 'NoSuchBucket', 'NotFound'):
            s3.create_bucket(Bucket=bucket)
        else:
            raise


def upload_to_s3(local_path: str, key: str, bucket: str = 'models') -> str:
    ensure_bucket(bucket)
    get_s3_client().upload_file(local_path, bucket, key)
    uri = f's3://{bucket}/{key}'
    print(f'Uploaded {local_path} -> {uri} '
          f'({os.path.getsize(local_path) / 1e6:.2f} MB)')
    return uri


def download_from_s3(key: str, local_path: str, bucket: str = 'models') -> str:
    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
    get_s3_client().download_file(bucket, key, local_path)
    print(f'Downloaded s3://{bucket}/{key} -> {local_path}')
    return local_path
