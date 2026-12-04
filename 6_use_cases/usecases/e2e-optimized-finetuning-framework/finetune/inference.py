"""
Inference client for SageMaker LMI (vLLM) endpoints.

Example:
    from inference import predict
    predict(["Generate the text:\n<input>"], endpoint="<endpoint-name>", profile_name="<profile>")
"""
import json
import logging
import os
import warnings
from pathlib import Path
from typing import Dict, List, Optional

os.environ["SAGEMAKER_INTERNAL_DISABLE_LOGGING"] = "1"
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.CRITICAL)

import boto3
import yaml
from sagemaker.core.resources import Endpoint

AWS_SETUP_CONFIG = Path(__file__).resolve().parent / "configs" / "aws_setup.yaml"


def _extract_body(invoke_output) -> object:
    """Decode and JSON-parse the response body from an InvokeEndpointOutput."""
    body = invoke_output.body
    # body may be bytes, a streaming body with .read(), or already-decoded text
    if hasattr(body, "read"):
        body = body.read()
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8")
    try:
        return json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return body


def predict(
    prompts: List[str],
    endpoint: str,
    region: Optional[str] = None,
    profile_name: Optional[str] = None,
    parameters: Optional[Dict] = None,
) -> List[str]:
    """
    Send prompts to a SageMaker LMI endpoint and return generated text.

    Uses the SageMaker v3 Python SDK (``sagemaker.core``) ``Endpoint`` resource
    rather than the v2 ``sagemaker.predictor.Predictor`` abstraction.

    Args:
        prompts: List of input text strings.
        endpoint: SageMaker endpoint name.
        region: AWS region of the endpoint (default: configs/aws_setup.yaml region).
        profile_name: AWS CLI profile name (None for default/instance role).
        parameters: Generation parameters (temperature, max_new_tokens, etc.)

    Returns:
        List of generated text strings, one per prompt (in order).
    """
    region = region or yaml.safe_load(AWS_SETUP_CONFIG.read_text())["region"]
    boto_session = boto3.Session(region_name=region, profile_name=profile_name)

    if parameters is None:
        parameters = {
            "max_new_tokens": 512,
            "temperature": 0.1,
            "do_sample": False,
        }

    endpoint_resource = Endpoint.get(endpoint, session=boto_session, region=region)

    # LMI rejects a list in "inputs", so send one request per prompt.
    outputs: List[str] = []
    for prompt in prompts:
        invoke_output = endpoint_resource.invoke(
            body=json.dumps({"inputs": prompt, "parameters": parameters}),
            content_type="application/json",
            accept="application/json",
        )
        response = _extract_body(invoke_output)
        outputs.append((response[0] if isinstance(response, list) else response)["generated_text"])
    return outputs
