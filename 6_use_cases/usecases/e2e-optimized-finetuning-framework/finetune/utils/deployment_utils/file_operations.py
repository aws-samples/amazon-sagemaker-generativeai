import os
import shutil
import tarfile
from typing import Any

from botocore.exceptions import ClientError

from utils.logging_util import get_logger

logger = get_logger(__name__)


def ensure_bucket_exists(
    s3_client: Any,
    bucket: str,
    region: str,
    secure: bool = True,
) -> None:
    """
    Ensure an S3 bucket exists, creating it if necessary. Single source of truth
    for bucket creation across the framework (data, deployment, and metadata buckets).

    - Uses ``head_bucket`` to check existence.
    - Creates only on 404 / NoSuchBucket; re-raises other errors (e.g. 403 Forbidden)
      instead of masking them.
    - Applies the region-aware ``LocationConstraint`` (omitted for ``us-east-1``).
    - By default, also enables default SSE-S3 (AES256) encryption and blocks all
      public access on a bucket it creates. Every bucket this framework creates
      holds training data or model artifacts, so this is on for all of them.
      Existing buckets are left as they are.

    Args:
        s3_client: A boto3 S3 client already bound to the target account/region.
        bucket: The bucket name.
        region: The AWS region the bucket should live in.
        secure: Apply encryption + public-access-block after creation (default True).
    """
    try:
        s3_client.head_bucket(Bucket=bucket)
        # SageMaker needs S3 data in its own region; S3 reports us-east-1 as None.
        actual_region = s3_client.get_bucket_location(Bucket=bucket)["LocationConstraint"] or "us-east-1"
        if region and actual_region != region:
            raise ValueError(f"S3 bucket '{bucket}' is in {actual_region}, expected {region}.")
        logger.info(f"S3 bucket '{bucket}' already exists in {actual_region}.")
        return
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "")
        if error_code not in ("404", "NoSuchBucket"):
            # e.g. 403 Forbidden — surface the real error instead of trying to create.
            logger.error(f"Error checking bucket '{bucket}': {e}")
            raise

    logger.info(f"S3 bucket '{bucket}' not found. Creating it in {region}...")
    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=bucket)
        else:
            s3_client.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        logger.info(f"S3 bucket '{bucket}' created successfully in {region}.")
    except ClientError as create_err:
        logger.error(f"Failed to create S3 bucket '{bucket}': {create_err}")
        raise

    if secure:
        s3_client.put_bucket_encryption(
            Bucket=bucket,
            ServerSideEncryptionConfiguration={
                "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]
            },
        )
        s3_client.put_public_access_block(
            Bucket=bucket,
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )
        logger.info(f"Applied encryption + public-access-block to bucket '{bucket}'.")


def safe_extract_tar(tar: tarfile.TarFile, path: str) -> None:
    """
    Extract a tar archive into ``path`` without letting any member escape it.

    Uses the standard library's ``data`` extraction filter (PEP 706) where it is
    available, which rejects absolute paths, ``..`` traversal, links that point
    outside the destination, and device files. On interpreters without it, every
    member is checked by hand, and symlinks and hardlinks are refused outright.

    Args:
        tar: An open ``tarfile.TarFile``.
        path: Extraction destination directory.

    Raises:
        ValueError: If a member would be written outside ``path`` or is a link
            (fallback path only; the ``data`` filter raises ``tarfile.FilterError``).
    """
    if hasattr(tarfile, "data_filter"):
        tar.extractall(path=path, filter="data")
        return

    dest = os.path.realpath(path)
    for member in tar.getmembers():
        if member.issym() or member.islnk():
            raise ValueError(f"Refusing to extract link member: {member.name}")
        target = os.path.realpath(os.path.join(dest, member.name))
        if os.path.commonpath([dest, target]) != dest:
            raise ValueError(f"Path traversal attempt detected: {member.name}")

    tar.extractall(path=dest)  # nosec B202 - every member validated above


def setup_folder(folder_path: str) -> None:
    """
    Ensure the folder is set up by cleaning any existing content and creating a new folder.

    Args:
        folder_path (str): The directory path to set up.
    """
    try:
        if os.path.exists(folder_path):
            logger.debug(f"Folder {folder_path} exists. Deleting it for a clean setup.")
            shutil.rmtree(folder_path)
        os.makedirs(folder_path)
        logger.debug(f"New folder {folder_path} created.")
    except OSError as e:
        logger.error(f"Failed to set up folder {folder_path}: {e}")
        raise e


def extract_tarfile(file_path: str, destination_path: str) -> None:
    """
    Extract a .tar.gz file to the specified folder and remove the tar file after extraction.

    Args:
        file_path (str): Path to the .tar.gz file to be extracted.
        destination_path (str): Path where the contents should be extracted.

    Raises:
        Exception: If extraction fails.
    """
    try:
        logger.info(f"Extracting {file_path} to {destination_path}...")
        with tarfile.open(file_path, "r:gz") as tar:
            safe_extract_tar(tar, destination_path)
        os.remove(file_path)
        logger.info(f"Successfully extracted {file_path} and removed the tar file.")
    except (tarfile.TarError, OSError, ValueError) as e:
        logger.error(f"Error extracting {file_path} to {destination_path}: {e}")
        raise e
