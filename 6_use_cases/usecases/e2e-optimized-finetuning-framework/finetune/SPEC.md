# SPEC: Model Optimization — SageMaker LLM Fine-Tuning & Deployment Framework

## 1. Overview

A configuration-driven framework for fine-tuning Large Language Models with Parameter-Efficient Fine-Tuning (PEFT) methods on Amazon SageMaker, and deploying the resulting models to optimized inference endpoints. The framework covers the full lifecycle: config validation, data preparation, PEFT training via SageMaker training jobs, packaging with SageMaker Large Model Inference (LMI) containers, endpoint deployment, and inference.

The workflow is orchestrated through a single CLI entry point (`main.py`) driven by YAML configuration files in `configs/`.

## 2. Goals

- Fine-tune base LLMs (default `Qwen/Qwen3-1.7B`) using PEFT methods with minimal code changes.
- Keep all tunable behavior in declarative YAML configs rather than in code.
- Automate AWS resource setup (S3 buckets, SageMaker sessions, execution roles).
- Support optimized inference deployment via SageMaker LMI (TensorRT-LLM or vLLM backends).
- Track training and deployment metadata for reproducibility.

## 3. Non-Goals

- Full-parameter fine-tuning as a primary path (PEFT is the default; falls back to `fft` label only when an unknown method is given).
- Multi-node distributed training (training uses `instance_count=1`).
- A managed UI — interaction is via CLI and notebooks.
- The deprecated FasterTransformer deployment path (fully superseded by LMI; the old assets have been removed).

## 4. Architecture

### 4.1 Workflow Phases

1. **Configuration & Setup** — Load and validate YAML configs; initialize AWS services (SageMaker session, S3), resolving region, profile, and execution role.
2. **Data Preparation** — Load CSV data, optional quality check, train/test split (default 15% test), convert to JSON, upload to S3.
3. **Model Training** — Load HuggingFace base model, apply PEFT config, launch a SageMaker training job on a GPU instance, poll to completion, save artifacts to S3, compute metrics.
4. **Model Deployment** — Retrieve trained model from S3, repackage with `serving.properties` for the LMI container, deploy a SageMaker endpoint.
5. **Inference** — Send prompts to the LMI endpoint and return generated text.

### 4.2 Key Components

| Component | File | Responsibility |
|-----------|------|----------------|
| CLI entry point | `main.py` | Arg parsing, validation, orchestration of train/deploy |
| Training orchestration | `launch_training.py` | Config load, AWS connect, dataset update, submit + poll SageMaker training job |
| In-job training script | `training_thread.py` | Runs inside the SageMaker job: load model/tokenizer/data, train + eval loop, save |
| Deployment orchestration | `launch_deployment.py` | Config load, invoke LMI deployment, record metadata |
| LMI deployment | `utils/deployment_utils/deploy_lmi.py` | Repackage model, create `serving.properties`, deploy endpoint |
| Inference client | `inference.py` | Predict against an LMI endpoint via the `sagemaker.core` `Endpoint` resource |
| AWS manager | `services/awsmanager_service.py` | SageMaker session, S3 client, bucket auto-create, role resolution |
| Config loading | `utils/config_util.py` | Load/validate YAML, defaults, and (separately) account/region-unique bucket naming |
| Shared S3/file ops | `utils/deployment_utils/file_operations.py` | Canonical `ensure_bucket_exists` helper, tar extraction, uploads |
| Metadata tracking | `utils/metadata_manager.py` | Record training/deployment history to S3 |
| Data prep | `utils/data_loading_util.py`, `utils/training_utils/data_prep.py` | Load CSV, split, convert to JSON, tokenize |
| Evaluation | `utils/training_utils/evaluation.py` + `bertscore/`, `rouge/`, `google_bleu/` | Compute ROUGE, BLEU, BERTScore |
| Exceptions | `exceptions.py` | Custom exception hierarchy (`FinetuneException` and subclasses) |
| Constants | `constants.py` | PEFT method list, tokenizer settings, seed data bucket |

## 5. Configuration

All configuration lives in `configs/*.yaml`, loaded and merged by `import_yaml_files()` (keyed by file stem).

- **`aws_setup.yaml`** — `region`, `default_bucket`. Role is intentionally **not** stored here (passed via `--role` CLI arg, `SAGEMAKER_ROLE` env var, or auto-detected inside SageMaker).
- **`data.yaml`** — `update_input_data`, `s3_input_data_folder`, `s3_input_data_file`, `test_size` (default 0.15). `s3_root_folder` defaults to `finetune-blog`.
- **`training.yaml`** — `model_id`, `training_type` (`ia3` | `lora` | `p_tune` | `prompt_tuning`), `training_instance`, `data_params` (sequence lengths, batch sizes, data fraction), per-method PEFT params, `training_params` (`num_epochs`, `lr`, `wt_decay`), `metric_type` (`lexical` | `semantic`), and `package_versions` (transformers/pytorch/py versions for the estimator).
- **`deployment.yaml`** — `engine` (`tensorrt-llm` | `vllm`), `deployment_instance`, `initial_instance_count`, `s3_deployment_bucket`, `tensor_parallel_degree`, `max_model_len`, `dtype`, and engine-specific `trt_llm` / `vllm` blocks; plus smoke-test `input_text`.
- **`generation.yaml`** — Inference generation params (`max_new_tokens`, `do_sample`, `top_k`, `top_p`, `num_return_sequences`).

Config behaviors:
- `check_configs_and_files()` requires `aws_setup.yaml` and `data.yaml` to exist.
- Default bucket names (`finetune-blog`, `finetune-blog-deployment`) get the caller's AWS account ID and region appended for per-account, per-region uniqueness (deterministic, not randomized); this is applied once an AWS identity is resolved (in `AWSManager` for the training/data path and in `launch_deployment` for the deployment path), so `import_yaml_files()` itself stays free of AWS calls. The data and deployment buckets are suffixed with their own regions (`aws_setup.region` vs `deployment.aws_region`). User-customized names are left unchanged.

## 6. Interfaces

### 6.1 CLI (`main.py`)

| Flag | Description |
|------|-------------|
| `--train` | Enable training |
| `--deploy` | Enable deployment |
| `--profile` | AWS CLI profile name |
| `--role` | SageMaker execution role ARN |
| `--model_name` | Trained model / training job name (required to deploy without training) |
| `--endpoint_name` | Target endpoint name (auto-generated as `{job}-endpoint` if omitted) |
| `--s3_folder_existance` | Model artifacts already exist in deployment bucket |
| `--train_dataset_quality_check` | Run data quality check only |

Validation rules: at least one of `--train` / `--deploy` required; `--model_name` required when deploying without training.

Examples:
```bash
python main.py --train
python main.py --train --deploy
python main.py --deploy --model_name <job-name> --endpoint_name <job-name>-endpoint
```

### 6.2 Inference API (`inference.py`)

```python
predict(prompts: List[str], endpoint: str, region: str = "us-east-1",
        profile_name: Optional[str] = None, parameters: Optional[Dict] = None) -> List[str]
```
Uses the SageMaker v3 SDK `sagemaker.core` `Endpoint` resource (`Endpoint.get(...).invoke(...)`) with explicit JSON encode/decode; normalizes list/dict/string responses from the LMI backend into a list of generated strings. Note: this is a standalone client — the CLI (`main.py`) does not call it, and the tutorial notebook performs inference directly via a boto3 `sagemaker-runtime` client.

## 7. Data

- **Input:** CSV containing input/output text columns (sample: `data/synthetic_XBR_training_set.csv`). Records are converted to JSON objects of the form `{"Input_Info": ..., "Target_Summary": ...}`.
- **Split:** Stratified train/test split on `input_type`, default `test_size = 0.15`.
- **Seed data:** For first-time users with auto-created buckets, sample data is sourced from `SEED_DATA_BUCKET` / `SEED_DATA_ROOT_FOLDER` (`finetune-blog`).

## 8. Fine-Tuning Methods

Defined in `constants.PEFT_METHODS`: `ia3`, `lora`, `p_tune`, `prompt_tuning`. Each has a corresponding block in `training.yaml` (e.g., LoRA `r`/`alpha`/`dropout`/`target_modules`; IA3 `target_modules`/`feedforward_modules`; P-Tuning / Prompt Tuning virtual token counts). Optional 8-bit quantization via `load_in_8bit`.

## 9. Evaluation

- `metric_type: lexical` → ROUGE, BLEU (via bundled `rouge/`, `google_bleu/` implementations).
- `metric_type: semantic` → BERTScore.
- Per-epoch metrics recorded alongside train/eval perplexity, loss, and timing; results saved as `final_results`.

## 10. Deployment (SageMaker LMI)

- LMI Deep Learning Container images pinned per region (`djl-inference:0.29.0-lmi11.0.0-cu124`), with a fallback URI constructed from the region.
- `serving.properties` is generated from `deployment.yaml` (engine, model S3 URI, tensor parallel degree, dtype, max model length, and engine-specific batching/memory options).
- Model artifacts are downloaded from the training output, repackaged (with safe tar extraction guarding against path traversal), and re-uploaded to the deployment bucket.
- The endpoint is created using the **SageMaker v3 Python SDK (`sagemaker.core`) resource objects**: `Model.create` → `EndpointConfig.create` → `Endpoint.create`, followed by `Endpoint.wait_for_status("InService")`. (This replaced the earlier v2 `sagemaker.model.Model.deploy` abstraction.) S3 object operations remain on boto3, since `sagemaker.core` does not cover them.
- `--s3_folder_existance` reuses previously uploaded `lmi-model.tar.gz` and skips repackaging.
- The `end_to_end_tutorial.ipynb` notebook performs the same deployment (and cleanup) via `sagemaker.core` resources, consistent with `deploy_lmi.py`.

## 11. AWS Resource Management

- **Bucket creation** is centralized in `ensure_bucket_exists()` (`utils/deployment_utils/file_operations.py`) — a single, region-aware, 403-safe helper with an optional `secure=True` mode (SSE-AES256 + public-access-block). `AWSManager`, `deploy_lmi`, `MetadataManager`, and the tutorial notebook all delegate to it.
- **`AWSManager`** (`services/awsmanager_service.py`): creates SageMaker sessions (with retry/backoff via `tenacity`), connects to S3, ensures the configured bucket exists via `ensure_bucket_exists`, applies account/region-unique bucket names, and resolves the execution role by priority: CLI arg → `get_execution_role()` → config → `SAGEMAKER_ROLE` env var.
- **`MetadataManager`** (`utils/metadata_manager.py`): stores training/deployment history in a `finetune-metadata-{account_id}` S3 bucket created via `ensure_bucket_exists(secure=True)` (SSE-AES256, public access blocked). Provides helpers for last job name, last endpoint, and a ready-to-run deploy command.

## 12. Dependencies

Python 3.12. Key packages (`requirements.txt`, bounded/pinned to reduce env drift): `sagemaker` (v2, for the CLI training estimator), `sagemaker-core` + `sagemaker-train` (v3), `transformers==4.57.6`, `accelerate`, `bitsandbytes`, `datasets`, `peft`, `evaluate`, `rouge-score`, `bert-score`, `nltk`, `tenacity`, `structlog`, `scikit-learn`, `pandas`, `numpy`.

## 13. Security Considerations

- No AWS account IDs or roles committed to config; role provided at runtime.
- Metadata bucket created with server-side encryption and full public-access block.
- Tar extraction validates member paths to prevent path traversal.
- S3 uploads use `bucket-owner-full-control` ACL.

## 14. Repository Layout

```
model-optimization/
├── main.py                      # CLI entry point
├── launch_training.py           # Training orchestration
├── launch_deployment.py         # Deployment orchestration
├── training_thread.py           # In-job training script
├── inference.py                 # Endpoint inference client
├── constants.py / exceptions.py
├── configs/                     # YAML configs (aws_setup, data, training, deployment, generation)
├── data/                        # Sample training CSV
├── services/                    # AWSManager
├── utils/
│   ├── config_util.py, data_loading_util.py, metadata_manager.py, ...
│   ├── training_utils/          # model/data/optimizer prep, training, evaluation, metrics
│   └── deployment_utils/        # deploy_lmi.py, file_operations.py
├── end_to_end_tutorial.ipynb    # Walkthrough notebook (train → deploy → infer)
├── README.md
└── SPEC.md                      # This document
```

## 15. Notes & Known Gaps

- `README.md` has been reconciled with the current implementation (`Qwen/Qwen3-1.7B`, `configs/aws_setup.yaml`, LMI-based deployment). The older FLAN-T5 / `aws_credentials.yaml` / FasterTransformer references have been removed.
- Deployment (both the `deploy_lmi.py` library path and the tutorial notebook) uses the SageMaker v3 SDK `sagemaker.core` resources. S3 object operations still use boto3 because `sagemaker.core` does not provide them.
- `configs/training.yaml` `package_versions` selects the SageMaker HuggingFace DLC image tag for the `python main.py --train` CLI path (`transformers 4.56.2` / `pytorch 2.8.0` / `py312`). These are container image tags, not pip versions. `requirements.txt` pins `transformers==4.57.6`, which is installed on top of the container at job start; the tutorial notebook resolves the same DLC via `image_uris.retrieve`, reading the versions from `package_versions`.
- The `djl-tensorrtllm` / LMI container versions should be confirmed available in the target region before deployment.
- The legacy FasterTransformer assets (`*.old` files, `fastertransformer-t5.old/`) and the redundant `user_guide.txt` have been removed; git history preserves them if needed.
