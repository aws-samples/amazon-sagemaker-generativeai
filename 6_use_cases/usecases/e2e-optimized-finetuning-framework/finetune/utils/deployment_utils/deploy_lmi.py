"""Model deployment using SageMaker Large Model Inference (LMI) containers with vLLM."""
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from botocore.exceptions import ClientError

from utils.deployment_utils.file_operations import (
    ensure_bucket_exists,
    safe_extract_tar,
)
from constants import AWS_DLC_ACCOUNT
from utils.logging_util import get_logger

logger = get_logger(__name__)


LMI_IMAGE_TAG = "0.38.0-lmi30.0.0-cu130"
LMI_DTYPES = ("bf16", "fp16", "fp32")
# Merged weights are deployed; vLLM would also try to load these adapter files.
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json")


def get_lmi_image_uri(region: str) -> str:
    """Get the LMI container image URI for a given region."""
    return f"{AWS_DLC_ACCOUNT}.dkr.ecr.{region}.amazonaws.com/djl-inference:{LMI_IMAGE_TAG}"


def _create_serving_properties(configs: Dict) -> str:
    """Create serving.properties for LMI; weights are loaded from /opt/ml/model."""
    deploy_cfg = configs["deployment"]
    if deploy_cfg["engine"] != "vllm":
        raise ValueError(f"Unsupported engine '{deploy_cfg['engine']}'; only 'vllm' is supported.")
    if deploy_cfg["dtype"] not in LMI_DTYPES:
        raise ValueError(f"Unsupported dtype '{deploy_cfg['dtype']}'; use one of {LMI_DTYPES}.")

    vllm_cfg = deploy_cfg.get("vllm", {})
    lines = [
        "engine=Python",
        "option.rolling_batch=vllm",
        f"option.tensor_parallel_degree={deploy_cfg['tensor_parallel_degree']}",
        f"option.dtype={deploy_cfg['dtype']}",
        f"option.max_model_len={deploy_cfg['max_model_len']}",
        f"option.gpu_memory_utilization={vllm_cfg.get('gpu_memory_utilization', 0.9)}",
        f"option.max_rolling_batch_size={vllm_cfg.get('max_num_seqs', 64)}",
    ]
    return "\n".join(lines) + "\n"


def _upload_model_artifacts(
    configs: Dict,
    training_job_name: str,
    aws_manager: Any,
) -> str:
    """
    Download the trained model, add serving.properties, and upload the uncompressed
    model folder to the deployment bucket.

    Returns:
        S3 prefix URI of the model folder.
    """
    deploy_cfg = configs["deployment"]
    bucket = deploy_cfg["s3_deployment_bucket"]
    region = configs["aws_setup"]["region"]
    source_bucket = configs["aws_setup"]["default_bucket"]

    # Connect to S3
    import boto3
    session = boto3.Session(
        region_name=region,
        profile_name=configs["aws_setup"].get("profile_name"),
    )
    s3_client = session.client("s3")

    ensure_bucket_exists(s3_client, bucket, region)

    # Download model.tar.gz from training output
    source_key = os.path.join(
        configs["data"].get("s3_root_folder", "finetune-blog"),
        "results",
        training_job_name,
        "output/model.tar.gz",
    )

    temp_dir = Path(tempfile.mkdtemp(prefix="lmi_deploy_"))
    tar_path = temp_dir / "model.tar.gz"
    model_dir = temp_dir / "model"

    try:
        logger.info(f"Downloading model from s3://{source_bucket}/{source_key}")
        s3_client.download_file(source_bucket, source_key, str(tar_path))

        # Extract model (rejects traversal, unsafe links and device files)
        model_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(str(tar_path), "r:gz") as tar:
            safe_extract_tar(tar, str(model_dir))
        logger.info("Model extracted successfully.")

        for name in ADAPTER_FILES:
            (model_dir / name).unlink(missing_ok=True)

        # Create serving.properties
        serving_path = model_dir / "serving.properties"
        serving_path.write_text(_create_serving_properties(configs))
        logger.info(f"Created serving.properties with engine={deploy_cfg['engine']}")

        # Upload the uncompressed model folder (SageMaker copies it to /opt/ml/model).
        dest_prefix = f"{training_job_name}/model"
        for root, dirs, files in os.walk(str(model_dir)):
            for filename in files:
                local_path = os.path.join(root, filename)
                relative_path = os.path.relpath(local_path, str(model_dir))
                s3_key = f"{dest_prefix}/{relative_path}"
                s3_client.upload_file(local_path, bucket, s3_key)

        model_prefix_uri = f"s3://{bucket}/{dest_prefix}/"
        logger.info(f"Model artifacts uploaded to {model_prefix_uri}")
        return model_prefix_uri

    finally:
        shutil.rmtree(str(temp_dir), ignore_errors=True)


def _resolve_role(configs: Dict) -> str:
    """
    Resolve the SageMaker execution role ARN.

    Priority: config 'role' > SAGEMAKER_ROLE env var > SageMaker execution role.

    Raises:
        ValueError: If no role can be resolved.
    """
    role = configs["aws_setup"].get("role")
    if not role:
        role = os.environ.get("SAGEMAKER_ROLE")
    if not role:
        try:
            from sagemaker.core.helper.session_helper import get_execution_role

            role = get_execution_role()
        except Exception:
            raise ValueError(
                "SageMaker execution role required. Set via config, env var, or run in SageMaker."
            )
    return role


def _instance_settings(deploy_cfg: Dict) -> Dict[str, Any]:
    """ProductionVariant instance fields: priority-ordered instance_pools, else one instance type."""
    from sagemaker.core.shapes import InstancePool

    pools = deploy_cfg.get("instance_pools")
    if pools:
        logger.info(f"  Instance pools (priority order): {pools}")
        return {
            "instance_pools": [
                InstancePool(instance_type=t, priority=i) for i, t in enumerate(pools, start=1)
            ],
            "variant_instance_provision_timeout_in_seconds": deploy_cfg.get(
                "instance_provision_timeout_seconds", 1800
            ),
        }
    logger.info(f"  Instance: {deploy_cfg['deployment_instance']}")
    return {"instance_type": deploy_cfg["deployment_instance"]}


def _deploy_endpoint(
    configs: Dict,
    model_data_url: str,
    training_job_name: str,
    endpoint_name: str,
) -> None:
    """
    Create a SageMaker Model and deploy to an endpoint using the LMI container.

    Uses the SageMaker v3 Python SDK (``sagemaker.core``) resource objects
    (``Model`` -> ``EndpointConfig`` -> ``Endpoint``) rather than boto3 or the
    v2 ``sagemaker.model.Model`` abstraction.

    Args:
        configs: Full configuration dictionary.
        model_data_url: S3 prefix of the model folder.
        training_job_name: Name of the training job (used as model name).
        endpoint_name: Desired endpoint name.
    """
    import boto3
    from sagemaker.core.resources import Endpoint, EndpointConfig, Model
    from sagemaker.core.shapes import (
        ContainerDefinition,
        ModelDataSource,
        ProductionVariant,
        S3ModelDataSource,
    )

    deploy_cfg = configs["deployment"]
    region = configs["aws_setup"]["region"]

    # A boto3 session carries region + profile into the sagemaker.core resources.
    boto_session = boto3.Session(
        region_name=region,
        profile_name=configs["aws_setup"].get("profile_name"),
    )

    role = _resolve_role(configs)
    image_uri = get_lmi_image_uri(region)

    logger.info(f"Deploying model to endpoint: {endpoint_name}")
    logger.info(f"  Image: {image_uri}")
    logger.info(f"  Model data: {model_data_url}")
    logger.info(f"  Engine: {deploy_cfg['engine']}")

    # 1. Create the Model (LMI image + uncompressed S3 model folder), reusing it if it exists.
    try:
        boto_session.client("sagemaker").describe_model(ModelName=training_job_name)
        logger.info(f"Model '{training_job_name}' already exists; reusing it.")
        model_exists = True
    except ClientError as e:
        if e.response["Error"]["Code"] != "ValidationException":
            raise
        model_exists = False

    if not model_exists:
        Model.create(
            model_name=training_job_name,
            primary_container=ContainerDefinition(
                image=image_uri,
                model_data_source=ModelDataSource(
                    s3_data_source=S3ModelDataSource(
                        s3_uri=model_data_url,
                        s3_data_type="S3Prefix",
                        compression_type="None",
                    )
                ),
            ),
            execution_role_arn=role,
            session=boto_session,
            region=region,
        )
        logger.info(f"Model '{training_job_name}' created.")

    # 2. Create the EndpointConfig with a single production variant.
    endpoint_config_name = f"{endpoint_name}-config"
    EndpointConfig.create(
        endpoint_config_name=endpoint_config_name,
        production_variants=[
            ProductionVariant(
                variant_name="AllTraffic",
                model_name=training_job_name,
                initial_instance_count=deploy_cfg["initial_instance_count"],
                initial_variant_weight=1.0,
                model_data_download_timeout_in_seconds=1800,
                container_startup_health_check_timeout_in_seconds=3600,
                **_instance_settings(deploy_cfg),
            )
        ],
        session=boto_session,
        region=region,
    )
    logger.info(f"EndpointConfig '{endpoint_config_name}' created.")

    # 3. Create the Endpoint and wait until it is InService.
    endpoint = Endpoint.create(
        endpoint_name=endpoint_name,
        endpoint_config_name=endpoint_config_name,
        session=boto_session,
        region=region,
    )
    logger.info("Waiting for endpoint to reach InService status...")
    endpoint.wait_for_status(target_status="InService", poll=30, timeout=3600)

    logger.info(f"Endpoint '{endpoint_name}' deployed successfully.")


def model_deployment(
    configs: Dict,
    training_job_name: str,
    endpoint_name: str,
    s3_folder_existance: bool = False,
    **kwargs,
) -> None:
    """
    Main deployment entrypoint. Downloads model, packages with LMI config, deploys endpoint.

    This is the drop-in replacement for the old FasterTransformer model_deployment function.

    Args:
        configs: Full configuration dictionary (must include 'deployment' key).
        training_job_name: Name of the SageMaker training job.
        endpoint_name: Desired SageMaker endpoint name.
        s3_folder_existance: If True, skip re-uploading model (already in S3).
    """
    deploy_cfg = configs.get("deployment", {})
    bucket = deploy_cfg["s3_deployment_bucket"]

    if s3_folder_existance:
        model_data_url = f"s3://{bucket}/{training_job_name}/model/"
        logger.info(f"Using existing model artifacts at {model_data_url}")
    else:
        logger.info("Preparing model artifacts for LMI deployment...")
        model_data_url = _upload_model_artifacts(configs, training_job_name, None)

    if deploy_cfg.get("deployment", True):
        _deploy_endpoint(configs, model_data_url, training_job_name, endpoint_name)

    logger.info(f"Deployment complete. Endpoint: {endpoint_name}")
