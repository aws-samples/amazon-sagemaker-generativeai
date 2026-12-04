# AWS SageMaker LLM Fine-Tuning Framework 🤖

A configuration-driven framework for fine-tuning Large Language Models (LLMs) using Parameter-Efficient Fine-Tuning (PEFT) methods on AWS SageMaker, with optimized deployment using SageMaker Large Model Inference (LMI) containers (vLLM backend).

> **Important:** This is sample code, for non-production usage. You should work with your security and legal teams to meet your organizational security, regulatory and compliance requirements before deployment.
>
> Running this sample creates billable AWS resources (a GPU training job and a GPU real-time endpoint). See [7.0 Cleanup](#70-cleanup) to remove them.

## Table of Contents

- [1.0 Key Features and Services](#10-key-features-and-services)
- [2.0 Architecture](#20-architecture)
  - [2.1 Overall Workflow](#21-overall-workflow)
- [3.0 Getting Started](#30-getting-started)
  - [3.1 Prerequisites](#31-prerequisites)
  - [3.2 Environment Setup](#32-environment-setup)
  - [3.3 Package Installation](#33-package-installation)
- [4.0 Configuration](#40-configuration)
  - [4.1 AWS Setup](#41-aws-setup)
  - [4.2 Training Configuration](#42-training-configuration)
  - [4.3 Data Configuration](#43-data-configuration)
  - [4.4 Deployment Configuration](#44-deployment-configuration)
  - [4.5 Generation Configuration](#45-generation-configuration)
- [5.0 Running the Application](#50-running-the-application)
  - [5.1 Training](#51-training)
  - [5.2 Deployment](#52-deployment)
  - [5.3 Training and Deployment](#53-training-and-deployment)
  - [5.4 Inference](#54-inference)
- [6.0 Troubleshooting](#60-troubleshooting)
- [7.0 Cleanup](#70-cleanup)
- [Security](#security)
- [License](#license)

## 1.0 Key Features and Services

### AWS Services
- **Amazon SageMaker** - Managed training jobs and inference endpoints
- **Amazon S3** - Data storage, model artifacts, and metadata tracking
- **SageMaker LMI (Large Model Inference)** - Optimized serving via vLLM
- **Multi-region support** - Deploy across AWS regions

### Fine-Tuning Methods (PEFT)
- **IA3 (Infused Adapter by Inhibiting and Amplifying Inner Activations)** - Efficient parameter scaling
- **LoRA (Low-Rank Adaptation)** - Low-rank matrix decomposition
- **P-Tuning** - Prompt-based tuning with learnable embeddings
- **Prompt Tuning** - Soft prompt optimization

### Evaluation Metrics
- **ROUGE** - Text summarization quality (lexical)
- **BLEU** - Translation and generation quality (lexical)
- **BERTScore** - Semantic similarity evaluation (semantic)

### Features
- Configuration-driven approach with YAML files
- Automatic data quality checking
- PEFT training with optional 8-bit quantization support
- Optimized inference with vLLM via SageMaker LMI
- Automatic S3 bucket provisioning and unique naming
- Training and deployment metadata tracking
- Multi-region deployment capabilities

## 2.0 Architecture

### 2.1 Overall Workflow

The following reference architecture illustrates the end-to-end flow — data analysis and
preparation, fine-tuning and evaluation, model versioning, and serving on a SageMaker
real-time endpoint — which mirrors this framework's train → deploy → infer lifecycle:

![SageMaker LLM fine-tuning and serving architecture](docs/images/scale-llm-finetuning-architecture.png)

> *Source: AWS Machine Learning Blog — [Scale LLM fine-tuning with Hugging Face and Amazon SageMaker AI](https://aws.amazon.com/blogs/machine-learning/scale-llm-fine-tuning-with-hugging-face-and-amazon-sagemaker-ai/).*

#### Phase 1: Configuration & Setup
```
User updates YAML configs → System validates configs → AWS session/role resolved →
Environment variables set → AWS services connected (SageMaker, S3)
```

**Key Components:**
- Configuration validation and loading via `utils/config_util.py`
- AWS service initialization via `services/awsmanager_service.py`
- Execution role resolution (CLI arg → SageMaker auto-detect → config → env var)

#### Phase 2: Data Preparation
```
CSV data loaded → Optional data quality check →
Stratified train/test split (default 85/15) → Convert to JSON →
Upload processed data to S3
```

**Key Components:**
- Data loading: `utils/data_loading_util.py`
- Quality checks: `utils/training_data_quality_check.py`
- Data preprocessing: `utils/training_utils/data_prep.py`

#### Phase 3: Model Training
```
HuggingFace base model loaded → PEFT config applied (IA3/LoRA/P-Tuning/Prompt Tuning) →
SageMaker training job launched on GPU instance → Model trained →
Artifacts saved to S3 → Evaluation metrics computed (ROUGE, BLEU, or BERTScore)
```

**Key Components:**
- Training orchestration: `launch_training.py` (submit + poll job)
- In-job training script: `training_thread.py`
- Model preparation: `utils/training_utils/model_prep.py`
- Optimizer setup: `utils/training_utils/optimizer_prep.py`
- Training loop: `utils/training_utils/training.py`
- Evaluation: `utils/training_utils/evaluation.py`

#### Phase 4: Model Deployment
```
Trained model retrieved from S3 → Repackaged with serving.properties for LMI →
Uploaded to deployment bucket → SageMaker Model created →
Endpoint deployed with vLLM backend
```

**Key Components:**
- Deployment orchestration: `launch_deployment.py`
- LMI deployment: `utils/deployment_utils/deploy_lmi.py`
- File operations: `utils/deployment_utils/file_operations.py`

#### Phase 5: Inference
```
User sends text input → LMI endpoint processes request →
Model generates output → Response returned to user
```

**Key Components:**
- Inference client: `inference.py`
- Generation parameters: `configs/generation.yaml`

## 3.0 Getting Started

### 3.1 Prerequisites

Before using this framework, ensure you have:

1. **AWS Account** and an IAM role for SageMaker with:
   - The AWS managed policy `AmazonSageMakerFullAccess`, which covers training jobs,
     models, endpoints, `iam:PassRole` to SageMaker, ECR image pulls and CloudWatch Logs.
   - The scoped inline policy in [`docs/iam/finetune-buckets-policy.json`](docs/iam/finetune-buckets-policy.json),
     with `ACCOUNT_ID` replaced by your 12-digit account ID. It grants access to the two
     buckets this framework creates (`finetune-blog-<account>-<region>` and
     `finetune-blog-deployment-<account>-<region>`) and nothing else. If you set custom
     bucket names in the configs, change the bucket ARNs to match.

   Do not attach `AmazonS3FullAccess`: it grants read, write and delete on every bucket
   in the account, which this sample does not need. `AmazonSageMakerFullAccess` is itself
   broad; for anything beyond experimentation, replace it with a policy scoped to the
   SageMaker resources you use. See
   [Security best practices in IAM](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html).

2. **AWS CLI** installed and configured:
   - Follow the [AWS CLI Getting Started Guide](https://docs.aws.amazon.com/cli/latest/userguide/cli-chap-getting-started.html)
   - Prefer short-term credentials, for example `aws configure sso` or an assumed-role profile, over long-term access keys

3. **Python Environment**:
   - Python 3.12 (recommended)
   - CUDA-compatible GPU (for local testing, optional)

4. **SageMaker Studio or Notebook Instance** (Recommended):
   - Use an execution role with the two policies from step 1
   - When running inside SageMaker, the execution role is auto-detected

### 3.2 Environment Setup

#### Option 1: Virtual Environment (venv)

```bash
# Create virtual environment
python -m venv finetune-env

# Activate environment
# On macOS/Linux:
source finetune-env/bin/activate
# On Windows:
finetune-env\Scripts\activate
```

#### Option 2: Conda Environment (Recommended)

```bash
# Create conda environment
conda create --name finetune-env python=3.12 -y

# Activate environment
conda activate finetune-env
```

### 3.3 Package Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Install specific CUDA version for bitsandbytes
export BNB_CUDA_VERSION=121
pip install triton==2.0.0
```

## 4.0 Configuration

The framework uses YAML configuration files located in the `configs/` directory. Configs are loaded and merged by key (file stem). At minimum, `aws_setup.yaml` and `data.yaml` must exist.

### 4.1 AWS Setup

**File:** `configs/aws_setup.yaml`

```yaml
region: us-east-2
default_bucket: finetune-blog

# role: arn:aws:iam::ACCOUNT_ID:role/ROLE_NAME
# NOTE: Do NOT add role here to avoid exposing your AWS account ID in version control.
# Instead pass the role at runtime:
#   --role arn:aws:iam::ACCOUNT_ID:role/ROLE_NAME
#   export SAGEMAKER_ROLE=arn:aws:iam::ACCOUNT_ID:role/ROLE_NAME
# When running inside SageMaker, the role is auto-detected.
```

**Parameters:**
- `region`: AWS region for training, S3, deployment, and inference.
- `default_bucket`: S3 bucket for storing data and model artifacts.

> **Note:** If you leave the default bucket name (`finetune-blog`), the framework automatically appends your AWS account ID and region to make it unique per account and region (deterministic, not randomized) and creates the bucket if it does not exist. The deployment bucket (`finetune-blog-deployment`) is treated the same way. Custom bucket names are left unchanged.

**Execution role resolution priority:**
1. `--role` CLI argument
2. SageMaker `get_execution_role()` (when running inside SageMaker)
3. `role` key in `aws_setup.yaml`
4. `SAGEMAKER_ROLE` environment variable

> **Note: credentials, roles and running in SageMaker Studio**
>
> - **Credentials.** Every AWS session is created as `boto3.Session(region_name=..., profile_name=...)`. If you omit `--profile`, the standard AWS credential chain is used: environment variables, the default profile, or the instance or execution role.
> - **Inside SageMaker Studio or a notebook instance**, the execution role is detected automatically, so `--role` and `SAGEMAKER_ROLE` are not needed.
> - **Outside SageMaker** (a laptop or a cloud desktop), pass a role that trusts `sagemaker.amazonaws.com` with `--role` or `SAGEMAKER_ROLE`. Without one, the SDK falls back to your own identity, which SageMaker cannot assume, and the training job fails.
> - **S3 access.** The execution role must be able to read and write the `finetune-blog-<account>-<region>` and `finetune-blog-deployment-<account>-<region>` buckets. `AmazonSageMakerFullAccess` alone covers only buckets with "sagemaker" in the name, so also attach [`docs/iam/finetune-buckets-policy.json`](docs/iam/finetune-buckets-policy.json).
> - **Region.** Resources are created in the `region` set in `configs/aws_setup.yaml`, not in your Studio domain's region. Change it to match where you run.

### 4.2 Training Configuration

**File:** `configs/training.yaml`

```yaml
---
train_job_name: ~                       # Auto-generated if not specified
training_instance: 'ml.g5.2xlarge'
train_script: training_thread.py

model_id: 'Qwen/Qwen3-1.7B'
model_revision: &model_revision '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
training_type: ia3                      # Options: ia3, lora, p_tune, prompt_tuning

label_pad_token_id: -100

data_params:
    max_ip_len: 600
    max_op_len: 400
    train_data_frac: 1
    tr_batch_size: 2
    eval_batch_size: 2

task_prefix: |
             Generate the text:

common_peft_params:
    task_type: CAUSAL_LM
    inference_mode: False
```

**Key Parameters:**

| Parameter | Description | Options/Examples |
|-----------|-------------|------------------|
| `training_instance` | SageMaker instance type | `ml.g5.2xlarge`, `ml.g5.8xlarge`, `ml.g5.12xlarge` |
| `model_id` | Base model from HuggingFace | `Qwen/Qwen3-1.7B` |
| `model_revision` | Hugging Face commit SHA the model and tokenizer are loaded from. Pinned so every run uses the same weights; update it whenever you change `model_id` | `70d244cc…` |
| `training_type` | PEFT method | `ia3`, `lora`, `p_tune`, `prompt_tuning` |
| `max_ip_len` | Maximum input sequence length | 600 tokens |
| `max_op_len` | Maximum output sequence length | 400 tokens |
| `tr_batch_size` | Training batch size | 2 (adjust for GPU memory) |
| `eval_batch_size` | Evaluation batch size | 2 |

**PEFT Method Configurations:**

**IA3 (Default):**
```yaml
ia3:
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    feedforward_modules: ["gate_proj", "up_proj", "down_proj"]
```

**LoRA:**
```yaml
lora:
    r: 4
    lora_alpha: 32
    lora_dropout: 0.1
    target_modules: ["q_proj", "v_proj"]
    bias: none
```

**P-Tuning:**
```yaml
p_tune:
    num_virtual_tokens: 20
    encoder_hidden_size: 512
```

**Prompt Tuning:**
```yaml
prompt_tuning:
    num_virtual_tokens: 10
    prompt_tuning_init: TEXT
    tokenizer_name_or_path: 'Qwen/Qwen3-1.7B'
    tokenizer_kwargs:
        revision: *model_revision
    prompt_tuning_init_text: |
                             Summarize this info:
```

**Quantization, Training Parameters, and Package Versions:**
```yaml
load_in_8bit:
    True: False
    False: False

package_versions:
    transformers_version: "4.56.2"
    pytorch_version: "2.8.0"
    py_version: "py312"
    cuda_version: "cu129"
    os_version: "ubuntu22.04"

training_params:
    num_epochs: 1
    lr: 1.0e-2
    wt_decay: 1.0e-8

metric_type: 'lexical'   # Options: lexical (ROUGE/BLEU), semantic (BERTScore)

device: 'cuda:0'
```

### 4.3 Data Configuration

**File:** `configs/data.yaml`

```yaml
update_input_data: True
s3_input_data_folder: 'data'
s3_input_data_file: 'synthetic_XBR_training_set.csv'
test_size: 0.15
```

**Parameters:**
- `update_input_data`: Set to `True` to regenerate and upload training data.
- `s3_input_data_folder`: Folder in S3 for input data.
- `s3_input_data_file`: Name of the CSV file containing training data.
- `test_size`: Fraction of data for validation (0.15 = 15%).

> **Note:** `s3_root_folder` is optional and defaults to `finetune-blog` if not specified.

**Data Format:**
The CSV should contain input and output text columns; records are converted to JSON objects of the form `{"Input_Info": ..., "Target_Summary": ...}`. The split is stratified on an `input_type` column.

### 4.4 Deployment Configuration

**File:** `configs/deployment.yaml`

```yaml
# --- Engine Selection ---
engine: "vllm"

# --- Deployment Settings ---
deployment: True
deployment_instance: "ml.g5.xlarge"   # used when instance_pools is empty
initial_instance_count: 1
instance_pools:
  - ml.g6.xlarge
  - ml.g5.xlarge
  - ml.g6.2xlarge
  - ml.g5.2xlarge
  - ml.g6e.xlarge
instance_provision_timeout_seconds: 1800

# --- S3 Settings ---
s3_deployment_bucket: "finetune-blog-deployment"

# --- Model Settings ---
model_name: ~
endpoint_name: ~
tensor_parallel_degree: 1
max_model_len: 2048
dtype: "bf16"

# --- vLLM Specific ---
vllm:
  gpu_memory_utilization: 0.9
  max_num_seqs: 64
```

**Key Parameters:**
- `engine`: `vllm` (only supported engine).
- `instance_pools`: Endpoint instance types tried in priority order on insufficient capacity (max 5).
- `deployment_instance`: Single endpoint instance type, used when `instance_pools` is empty.
- `s3_deployment_bucket`: Bucket for repackaged model artifacts (auto-created if missing).
- `tensor_parallel_degree`, `max_model_len`, `dtype` (`bf16`, `fp16`, `fp32`): Core serving options.
- `vllm`: Batching and memory settings.

> **Note:** Deployment uses the SageMaker LMI Deep Learning Container
> (`djl-inference:0.38.0-lmi30.0.0-cu130`). The model is uploaded as an uncompressed folder
> with a generated `serving.properties` before the endpoint is created. Endpoint creation and the
> inference client use the SageMaker v3 Python SDK (`sagemaker.core`) resource objects
> (`Model`, `EndpointConfig`, `Endpoint`); S3 object operations use boto3.

### 4.5 Generation Configuration

**File:** `configs/generation.yaml`

```yaml
max_new_tokens: 400
do_sample: True
top_k: 50
top_p: 0.97
num_return_sequences: 1
```

## 5.0 Running the Application

The framework is driven by `main.py`.

### 5.1 Training

```bash
python main.py --train
```

**Optional: Data Quality Check Only**
```bash
python main.py --train --train_dataset_quality_check
```

This will:
1. Load and validate configurations
2. Connect to AWS services (SageMaker, S3)
3. Prepare and upload training data to S3
4. Launch a SageMaker training job and poll to completion
5. Save trained model artifacts to S3
6. Compute evaluation metrics and record training metadata

**Training Output:**
- Model artifacts saved to the results path in the default bucket.
- Training job name (needed for deployment): `{model-name}-{method}-YYYY-MM-DD-HH-MM-SS-SSS`
- Logs available in the SageMaker console / CloudWatch.

### 5.2 Deployment

Deploy a previously trained model to a SageMaker LMI endpoint:

```bash
python main.py --deploy \
    --model_name Qwen3-1-7B-ia3-2025-11-23-04-43-01-374 \
    --endpoint_name Qwen3-1-7B-ia3-2025-11-23-04-43-01-374-endpoint
```

**Parameters:**
- `--model_name`: Training job name identifying the model artifacts in S3.
- `--endpoint_name`: Endpoint name (auto-generated as `{model_name}-endpoint` if omitted).
- `--s3_folder_existance`: Add this flag if the repackaged model already exists in the deployment bucket.
- `--role` / `--profile`: Optional role ARN and AWS profile.

**Deployment from Existing S3 Model:**
```bash
python main.py --deploy \
    --model_name Qwen3-1-7B-ia3-2025-11-23-04-43-01-374 \
    --endpoint_name my-inference-endpoint \
    --s3_folder_existance
```

### 5.3 Training and Deployment

Train and immediately deploy:

```bash
python main.py --train --deploy
```

This completes training and deploys the model to an endpoint named `{training_job_name}-endpoint`.

### 5.4 Inference

Use the inference client to query a deployed endpoint:

```python
from inference import predict

outputs = predict(
    prompts=["Generate the text:\nnet_usage_actual_revenue_latest_month | +12.4B ..."],
    endpoint="Qwen3-1-7B-ia3-...-endpoint",
    parameters={"max_new_tokens": 512, "temperature": 0.1, "do_sample": False},
)
print(outputs)
```

## 6.0 Troubleshooting

### Issue 1: Out of Memory During Training

**Symptoms:** `RuntimeError: CUDA out of memory`

**Solutions:**
1. Reduce batch size in `configs/training.yaml`:
   ```yaml
   data_params:
       tr_batch_size: 1
       eval_batch_size: 1
   ```
2. Enable 8-bit quantization:
   ```yaml
   load_in_8bit:
       True: True
   ```
3. Use a larger instance type:
   ```yaml
   training_instance: 'ml.g5.12xlarge'
   ```

### Issue 2: SageMaker Execution Role Not Found

**Symptoms:**
```
ValueError: SageMaker execution role is required for training.
```

**Solutions:**
1. Pass the role explicitly: `python main.py --train --role arn:aws:iam::ACCOUNT_ID:role/ROLE_NAME`
2. Set the environment variable: `export SAGEMAKER_ROLE=arn:aws:iam::ACCOUNT_ID:role/ROLE_NAME`
3. Run inside SageMaker Studio / Notebook, where the role is auto-detected.

### Issue 3: AWS Credentials Not Found

**Symptoms:** `botocore.exceptions.NoCredentialsError: Unable to locate credentials`

**Solutions:**
1. Configure the AWS CLI, preferably with short-term credentials: `aws configure sso`
2. Pass an AWS profile: `python main.py --train --profile my-profile`
3. If you must use environment variables, use temporary credentials (for example from
   `aws sts assume-role`) and never commit them:
   ```bash
   export AWS_ACCESS_KEY_ID=...
   export AWS_SECRET_ACCESS_KEY=...
   export AWS_SESSION_TOKEN=...
   export AWS_DEFAULT_REGION=us-east-2
   ```

### Issue 4: SageMaker Training Job Fails

**Symptoms:** Training job shows "Failed" status.

**Solutions:**
1. Check CloudWatch logs for the detailed error.
2. Verify the execution role has `AmazonSageMakerFullAccess` and the bucket policy from
   [`docs/iam/finetune-buckets-policy.json`](docs/iam/finetune-buckets-policy.json), with the
   bucket ARNs matching your bucket names.
3. Ensure the instance type is available in your region.
4. Check S3 bucket permissions.

### Issue 5: Model Not Found in S3 During Deployment

**Symptoms:** `ClientError: The specified key does not exist`

**Solutions:**
1. Verify the training job completed successfully.
2. Confirm the `--model_name` matches the training job name.
3. Wait for model artifacts to finish uploading.
4. Use `--s3_folder_existance` only if the repackaged model already exists in the deployment bucket.

## 7.0 Cleanup

To avoid ongoing AWS charges, delete resources after use.

### Delete SageMaker Endpoint

```python
import boto3

sagemaker_client = boto3.client('sagemaker', region_name='us-east-2')

sagemaker_client.delete_endpoint(EndpointName='your-endpoint-name')
sagemaker_client.delete_endpoint_config(EndpointConfigName='your-endpoint-config-name')
sagemaker_client.delete_model(ModelName='your-model-name')
```

### Delete S3 Objects

```bash
# Delete a specific folder
aws s3 rm s3://your-bucket/finetune-blog/ --recursive

# Or delete an entire bucket
aws s3 rb s3://your-bucket --force
```

### Stop SageMaker Notebook Instance

```bash
aws sagemaker stop-notebook-instance --notebook-instance-name your-instance-name
```

---

## Additional Resources

- [AWS SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)
- [SageMaker Large Model Inference (LMI) Containers](https://docs.aws.amazon.com/sagemaker/latest/dg/large-model-inference-container-docs.html)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [PEFT Library Documentation](https://huggingface.co/docs/peft/)
- [Parameter-Efficient Fine-Tuning Methods](https://huggingface.co/blog/peft)

### Reference architectures & further reading (AWS blogs)

These AWS Machine Learning blog posts cover the PEFT techniques and LMI deployment
patterns this framework uses, and include reference architecture diagrams:

- [Advanced fine-tuning methods on Amazon SageMaker AI](https://aws.amazon.com/blogs/machine-learning/advanced-fine-tuning-methods-on-amazon-sagemaker-ai/) — overview of LoRA/QLoRA, Prompt Tuning, P-Tuning, and Prefix Tuning on SageMaker (the same PEFT family this framework implements).
- [Train a Large Language Model on a single Amazon SageMaker GPU with Hugging Face and LoRA](https://aws.amazon.com/blogs/machine-learning/train-a-large-language-model-on-a-single-amazon-sagemaker-gpu-with-hugging-face-and-lora/) — single-GPU PEFT training workflow and architecture.
- [Efficient and cost-effective multi-tenant LoRA serving with Amazon SageMaker](https://aws.amazon.com/blogs/machine-learning/efficient-and-cost-effective-multi-tenant-lora-serving-with-amazon-sagemaker/) — LMI-based serving of fine-tuned adapters.
- [Scale LLM fine-tuning with Hugging Face and Amazon SageMaker AI](https://aws.amazon.com/blogs/machine-learning/scale-llm-fine-tuning-with-hugging-face-and-amazon-sagemaker-ai/) — training-to-deployment pipeline patterns.

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

What the sample does by default:

- Buckets it creates get default SSE-S3 encryption and S3 Block Public Access.
- Models load with `trust_remote_code=False` from a pinned Hugging Face commit (`model_revision`).
- The execution role is resolved at runtime and never written to the configs.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file.

Third-party components keep their own licences:

- The evaluation metric modules under `utils/training_utils/` (ROUGE, Google BLEU, BERTScore, and the SacreBLEU 13a tokenizer) are adapted from Apache-2.0 projects. See [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).
- The base model (`Qwen/Qwen3-1.7B` by default) and the container images are downloaded at run time under their own licences. Review the model card on Hugging Face before using the model outside this sample.
