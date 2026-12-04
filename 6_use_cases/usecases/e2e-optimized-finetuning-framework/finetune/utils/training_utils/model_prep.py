import importlib.util
import logging
import os
import shutil
from typing import Any, Dict

from utils.logging_util import get_logger
from utils.training_utils.training_constants import PEFT_METHODS

logger = get_logger(__name__)


class ModelLoadErrorError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"Model Load Error: {self.message}"


def setup_paths(configs: Dict[str, Any]) -> None:
    """
    Set up paths for model, result, and dxfata directories based on the environment.

    Args:
        configs (dict): Configuration dictionary.
    """
    if "SM_MODEL_DIR" in os.environ:
        configs["model_dir"] = os.environ["SM_MODEL_DIR"]
        configs["result_dir"] = os.environ["SM_OUTPUT_DATA_DIR"]
        configs["data_path"] = os.environ["SM_CHANNEL_TRAIN_DATA"]
        logger.info("Spinning up a new training instance in Sagemaker.")
    else:
        configs["model_dir"] = "model"
        configs["result_dir"] = "results"
        configs["data_path"] = "data"
        logger.info("Initiating the training job in Sagemaker notebook.")
    return configs


def get_model_revision(configs: Dict[str, Any]) -> str:
    """
    Return the Hugging Face revision to load the base model and tokenizer from.

    ``training.model_revision`` in ``configs/training.yaml`` should be a commit SHA:
    a branch name such as ``main`` moves, so two runs could load different weights.
    Falls back to ``main`` with a warning when the key is missing.

    Args:
        configs (dict): Configuration dictionary.

    Returns:
        str: The revision to pass to ``from_pretrained``.
    """
    training_cfg = configs["training"]
    revision = training_cfg.get("model_revision")
    if not revision:
        logger.warning(
            f"training.model_revision is not set; loading the moving 'main' branch of "
            f"{training_cfg['model_id']}. Set it to a commit SHA for reproducible runs."
        )
        return "main"
    return str(revision)


peft_check = importlib.util.find_spec("peft")
if peft_check:
    logging.info("loading torch and its components")
    import torch
    from peft import (
        IA3Config,
        LoraConfig,
        PromptEncoderConfig,
        PromptTuningConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    def print_trainable_parameters(model: torch.nn.Module) -> None:
        """
        Logs the number of trainable parameters in the model.

        Args:
            model (torch.nn.Module): The PyTorch model whose parameters are to be analyzed.
        """
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        trainable_percentage = 100 * trainable_params / all_params if all_params else 0

        logger.info(
            f"Trainable parameters: {trainable_params} || "
            f"Total parameters: {all_params} || "
            f"Trainable%: {trainable_percentage:.2f}%"
        )

    def load_tokenizer_and_model(configs: Dict[str, Dict[str, str]]) -> tuple:
        """
        Load tokenizer and model based on configuration.

        Args:
            config (dict): Configuration dictionary.

        Returns:
            tuple: Tokenizer and model objects.
        """
        try:
            revision = get_model_revision(configs)
            tokenizer = AutoTokenizer.from_pretrained(
                configs["training"]["model_id"],
                revision=revision,  # Commit SHA from training.model_revision
                trust_remote_code=False,  # Security: disable arbitrary code execution
                padding_side="left",  # Required for decoder-only models
            )  # nosec B615 - revision from config (commit SHA), trust_remote_code disabled
            logger.info("Loaded tokenizer successfully")

            if configs["training"]["training_type"] in PEFT_METHODS:
                peft_args = {
                    **configs["training"][configs["training"]["training_type"]],
                    **configs["training"]["common_peft_params"],
                }

                if configs["training"]["training_type"] == "lora":
                    peft_config = LoraConfig(**peft_args)
                elif configs["training"]["training_type"] == "ia3":
                    peft_config = IA3Config(**peft_args)
                elif configs["training"]["training_type"] == "p_tune":
                    peft_config = PromptEncoderConfig(**peft_args)
                elif configs["training"]["training_type"] == "prompt_tuning":
                    peft_config = PromptTuningConfig(**peft_args)

                load_in_8bit = configs["training"]["load_in_8bit"].get(
                    configs.get("deployment", {}).get("engine") is not None, False
                )

                # Define common arguments
                kwargs = {
                    "pretrained_model_name_or_path": configs["training"]["model_id"],
                    "revision": revision,  # Commit SHA from training.model_revision
                    "trust_remote_code": False,  # Security: disable arbitrary code execution
                }

                # Add quantization config if 8-bit loading is enabled
                if load_in_8bit:
                    from transformers import BitsAndBytesConfig
                    kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

                # Add conditional arguments for optimized deployment
                deploy_cfg = configs.get("deployment", {})
                if deploy_cfg.get("engine"):
                    kwargs.update(
                        {
                            "device_map": "auto",
                            "torch_dtype": torch.float16,
                            "low_cpu_mem_usage": True,
                        }
                    )
                    logger.info("Currently loading model in float16")

                # Load the model
                model = AutoModelForCausalLM.from_pretrained(
                    **kwargs
                )  # nosec B615 - revision from config (commit SHA), trust_remote_code disabled

                if load_in_8bit:
                    model.save_pretrained(os.path.join(configs["model_dir"], "base_model"))
                    logger.info(
                        f"Saved base model in INT-8 format at: {os.path.join(configs['model_dir'], 'base_model')}"
                    )

                model = prepare_model_for_kbit_training(model)
                model = get_peft_model(model, peft_config)
                logger.info("Loading PEFT model successfully.")
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    configs["training"]["model_id"],
                    revision=revision,  # Commit SHA from training.model_revision
                    trust_remote_code=False,  # Security: disable arbitrary code execution
                )  # nosec B615 - revision from config (commit SHA), trust_remote_code disabled
                logger.info("Loading full foundational model successfully.")

            print_trainable_parameters(model)

            # Check the device of the model
            device = next(model.parameters()).device
            logger.info(f"Model is on: {device}")

            # Ensure pad token is set for decoder-only models
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model.generation_config.pad_token_id = tokenizer.pad_token_id

            return tokenizer, model
        except Exception as e:
            logger.error(f"Tokenizer and Model cannot be successfully loaded: {e}")
            raise ModelLoadErrorError(str(e))


def save_model(configs, model):
    """
    Save the model and relevant files.
    """
    code_path = os.path.join(configs["model_dir"], "code")
    os.makedirs(code_path, exist_ok=True)

    shutil.copyfile(
        os.path.join(os.path.dirname(__file__), "requirements.txt"),
        os.path.join(code_path, "requirements.txt"),
    )

    if configs["training"]["training_type"] in PEFT_METHODS:
        if not configs.get("deployment", {}).get("engine"):
            model.save_pretrained(os.path.join(configs["model_dir"], "peft_model"))
