import os
from pathlib import Path
from typing import Any, Dict

import yaml

from utils.logging_util import get_logger
from utils.training_utils.training_constants import TOKENIZERS_PARALLELISM

logger = get_logger(__name__)

# Resolve configs from the finetune package root (utils -> finetune -> configs)
CONFIGS_DIR: Path = (Path(__file__).resolve().parent.parent / "configs")

# Default base names used in the shipped config templates.
# If the user hasn't changed these, we append an account-derived suffix automatically
# so bucket names are unique per AWS account (deterministic, not randomized).
_DEFAULT_BASE_NAMES = {"finetune-blog"}
_DEFAULT_DEPLOYMENT_BASE_NAMES = {"finetune-blog-deployment"}


def _account_region_suffix(account_id: str, region: str) -> str:
    """
    Build a deterministic bucket suffix from the AWS account ID and region.

    Including the region keeps names unique per account *and* region — the same
    account deploying in multiple regions gets distinct buckets (an S3 bucket is
    tied to one region, so a plain account-only name would collide across regions).
    The same account+region always yields the same suffix, so names stay stable.
    """
    parts = [str(account_id).strip()]
    if region:
        parts.append(str(region).strip().lower())
    return "-".join(parts)


def apply_account_unique_bucket_names(
    configs: Dict[str, Dict[str, Any]], account_id: str, region: str = None
) -> None:
    """
    Make the shipped-default bucket names unique per AWS account and region by
    appending ``{account_id}-{region}``, for both the data bucket
    (``aws_setup.default_bucket``) and the deployment bucket
    (``deployment.s3_deployment_bucket``).

    Deterministic (account/region-derived, never randomized) and idempotent: names
    that the user has customized, or that already carry the suffix, are left
    unchanged. Safe to call more than once.

    Args:
        configs: Parsed configuration dictionary (modified in place).
        account_id: The AWS account ID (e.g. from STS ``get_caller_identity``).
        region: The AWS region (e.g. ``us-west-2``). If omitted, only the account
            ID is used. The data and deployment buckets may use different regions
            (``aws_setup.region`` vs ``deployment.aws_region``); each is suffixed
            with its own region when available.
    """
    if not account_id:
        logger.warning("No account_id provided; skipping account-unique bucket naming.")
        return

    # Data bucket — suffixed with the data/region from aws_setup (fallback to the arg).
    aws_cfg = configs.get("aws_setup", {})
    data_bucket = aws_cfg.get("default_bucket", "")
    if data_bucket in _DEFAULT_BASE_NAMES:
        data_region = aws_cfg.get("region") or region
        aws_cfg["default_bucket"] = f"{data_bucket}-{_account_region_suffix(account_id, data_region)}"
        logger.info(f"Auto-generated account/region-unique default_bucket: {aws_cfg['default_bucket']}")

    # Deployment bucket — suffixed with the deployment region (fallback to the arg).
    deploy_cfg = configs.get("deployment", {})
    deploy_bucket = deploy_cfg.get("s3_deployment_bucket", "")
    if deploy_bucket in _DEFAULT_DEPLOYMENT_BASE_NAMES:
        deploy_region = deploy_cfg.get("aws_region") or region
        deploy_cfg["s3_deployment_bucket"] = (
            f"{deploy_bucket}-{_account_region_suffix(account_id, deploy_region)}"
        )
        logger.info(
            f"Auto-generated account/region-unique s3_deployment_bucket: {deploy_cfg['s3_deployment_bucket']}"
        )


def _apply_data_defaults(configs: Dict[str, Dict[str, Any]]) -> None:
    """
    Apply default values for optional data config fields.

    ``s3_root_folder`` defaults to ``finetune-blog`` if not specified in data.yaml.
    Users can still override it by adding the key back to their YAML.
    """
    data_cfg = configs.get("data", {})
    if "s3_root_folder" not in data_cfg:
        data_cfg["s3_root_folder"] = "finetune-blog"
        logger.info("Using default s3_root_folder: finetune-blog")


def check_configs_and_files() -> None:
    """
    Verifies the existence of the 'configs' folder and required configuration files.

    Raises:
        FileNotFoundError: If the 'configs' folder or any required files are missing.
    """
    required_files: list[str] = ["aws_setup.yaml", "data.yaml"]

    if not CONFIGS_DIR.is_dir():
        logger.error(f"The '{CONFIGS_DIR}' folder does not exist.")
        raise FileNotFoundError(f"The '{CONFIGS_DIR}' folder does not exist.")

    missing_files: list[str] = [
        f for f in required_files if not (CONFIGS_DIR / f).is_file()
    ]

    if missing_files:
        missing_files_str: str = ", ".join(missing_files)
        logger.error(f"Missing required files in '{CONFIGS_DIR}': {missing_files_str}")
        raise FileNotFoundError(
            f"Missing required files in '{CONFIGS_DIR}': {missing_files_str}"
        )

    logger.info("All required files are present in the 'configs' folder.")


def load_yaml_file(yaml_file: Path) -> Dict[str, Any]:
    """
    Load a single YAML file and return its content as a dictionary.

    Args:
        yaml_file: The file path to the YAML file.

    Returns:
        Parsed YAML content.

    Raises:
        yaml.YAMLError: If there is an error during YAML parsing.
    """
    try:
        with yaml_file.open("r") as file:
            return yaml.safe_load(file)
    except yaml.YAMLError as exc:
        logger.error(f"Error loading {yaml_file}: {exc}")
        raise exc


def import_yaml_files() -> Dict[str, Dict[str, Any]]:
    """
    Load all YAML files from a given directory and return their contents in a dictionary.

    Returns:
        A dictionary where keys are file names (without extensions) and values are the contents of the YAML files.
    """
    all_configs: Dict[str, Dict[str, Any]] = {}

    if not CONFIGS_DIR.exists() or not CONFIGS_DIR.is_dir():
        logger.error(f"The provided path '{CONFIGS_DIR}' is not a valid directory.")
        return all_configs

    for yaml_file in CONFIGS_DIR.glob("*.yaml"):
        try:
            config_data: Dict[str, Any] = load_yaml_file(yaml_file)
            all_configs[yaml_file.stem] = config_data
        except yaml.YAMLError as e:
            # Continue to the next file if there's an error
            logger.error(f"Error loading YAML file '{yaml_file.name}': {e}")
            continue

    # Apply defaults for optional data config fields.
    # NOTE: Account-unique bucket naming is applied separately via
    # apply_account_unique_bucket_names() once an AWS identity is available,
    # so this loader stays free of AWS calls.
    _apply_data_defaults(all_configs)

    return all_configs


def load_env_config(configs: Dict[str, Dict[str, str]]) -> None:
    """
    Load environment configurations and set OS environment variables for parallelism and module directory.

    Args:
        configs: Configuration dictionary containing AWS credentials and input data paths.
    """
    # Set environment variable for tokenizer parallelism
    os.environ["TOKENIZERS_PARALLELISM"] = TOKENIZERS_PARALLELISM
    logger.info(f'Set TOKENIZERS_PARALLELISM to {os.environ["TOKENIZERS_PARALLELISM"]}')

    # Construct the SM_MODULE_DIR from the config and set the environment variable
    sm_module_dir: str = os.path.join(
        configs["aws_setup"]["default_bucket"],
        configs["data"]["s3_root_folder"],
        configs["data"]["s3_input_data_folder"],
    )
    os.environ["SM_MODULE_DIR"] = sm_module_dir
    logger.info(f'Set SM_MODULE_DIR to {os.environ["SM_MODULE_DIR"]}')
