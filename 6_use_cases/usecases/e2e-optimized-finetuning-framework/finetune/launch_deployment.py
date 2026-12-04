from utils import import_yaml_files, model_deployment
from utils.logging_util import get_logger

logger = get_logger(__name__)


def deployment_main(model_name, endpoint_name, s3_folder_existance, profile=None, role=None):
    """
    Main deployment function using SageMaker LMI (TensorRT-LLM or vLLM).

    Args:
        model_name: Training job name (identifies model artifacts in S3).
        endpoint_name: Desired SageMaker endpoint name.
        s3_folder_existance: If True, model artifacts already exist in deployment bucket.
        profile: AWS CLI profile name (optional).
        role: SageMaker execution role ARN (optional).
    """
    configs = import_yaml_files()

    # Add profile/role to configs if provided
    if profile:
        if "aws_setup" not in configs:
            configs["aws_setup"] = {}
        configs["aws_setup"]["profile_name"] = profile

    if role:
        if "aws_setup" not in configs:
            configs["aws_setup"] = {}
        configs["aws_setup"]["role"] = role

    # Apply account-unique names to the default (data) and deployment buckets before
    # any bucket is read below. Deterministic per AWS account, not randomized.
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError

    from utils.config_util import apply_account_unique_bucket_names

    try:
        _session = boto3.Session(
            region_name=configs.get("aws_setup", {}).get("region"),
            profile_name=profile,
        )
        _account_id = _session.client("sts").get_caller_identity()["Account"]
        apply_account_unique_bucket_names(
            configs, _account_id, region=configs.get("aws_setup", {}).get("region")
        )
    except (BotoCoreError, ClientError, KeyError) as e:
        logger.warning(
            f"Could not resolve AWS account ID for unique bucket naming: {e}. "
            "Using configured bucket names as-is."
        )

    logger.info(f"Starting deployment for model: {model_name}")
    logger.info(f"Endpoint name: {endpoint_name}")
    logger.info(f"Engine: {configs.get('deployment', {}).get('engine', 'not configured')}")

    # Initialize metadata tracking
    from utils.metadata_manager import MetadataManager
    metadata = MetadataManager(
        bucket=configs["aws_setup"]["default_bucket"],
        profile=profile,
    )
    logger.info("Metadata tracking initialized for deployment")

    # Deploy the model
    model_deployment(
        configs,
        training_job_name=model_name,
        endpoint_name=endpoint_name,
        s3_folder_existance=s3_folder_existance,
    )

    # Save deployment metadata
    metadata.record_deployment(
        model_name=model_name,
        endpoint_name=endpoint_name,
    )
    logger.info(f"Deployment metadata saved for endpoint: {endpoint_name}")
