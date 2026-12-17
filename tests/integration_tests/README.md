# Integration Tests: End-to-End Correctness Verification

Add integration testing to provide end-to-end correctness verification for CI/CD. It supports quickly validating the training pipeline by building small models on CPU, as well as validating real distributed training scenarios in an NPU environment, and checks numerical regressions by comparing against golden values.

## Key File Structure

```text
tests/integration_tests/
├── run_tests.sh                 # Shell entry point
├── test_suite/
│   └── base_suite.py            # List of test case recipes
├── scripts/
│   ├── run_tests.py             # Read config, prepare model, launch training
│   ├── gen_init_checkpoint.py   # Generate randomly initialized checkpoint on CPU
│   └── compare_metrics.py       # Extract metrics, compare with or update golden values
├── assets/
│   ├── tokenizer/              # Tokenizer, processor, and other configs used by small models
│   └── sft_test/               # Datasets used by small models
├── test_cases/<model>/<case>/
│   ├── config.yaml             # Training configuration for the case
│   └── golden_values_<platform>.json
```
Launch flow: `run_tests.sh` starts `run_tests.py`, which reads the case list of the specified suite in `test_suite`, then loads the corresponding YAML in `test_cases`. When no model path is provided, it calls `gen_init_checkpoint.py` to generate small-model weights on CPU; then it launches the training framework through torchrun. After training succeeds, `compare_metrics.py` extracts the per-step `loss` and `grad_norm` from the current TensorBoard logs, compares them with the golden values, or updates the baseline according to the configuration.

## Numerical Verification

### Golden Value

A golden value is a reference value recorded from a confirmed successful training run. `compare_metrics.py` extracts the `loss` and `grad_norm` of each training step from TensorBoard and saves them as JSON.
The golden value is stored in the same directory as the test case YAML, named `golden_values_cpu.json` and `golden_values_npu.json` respectively.

### Golden Value Configuration Switch

| Switch | Behavior |
| --- | --- |
| `UPDATE_GOLDEN: false`, suite has `compare=True` | Compare against the existing baseline; fail if any step exceeds tolerance |
| `UPDATE_GOLDEN: true` | Write the current metrics as the new baseline without comparing against the old baseline |
| `UPDATE_GOLDEN: false`, `compare=False` | Only run training and skip metric comparison |

After establishing a baseline, set `UPDATE_GOLDEN` back to `false` in the YAML and keep `compare=True` in the suite.

### atol / rtol

These two metrics are used for numerical comparison of golden values. Each step must satisfy the following condition to pass:
```text
abs(actual - golden) <= atol + rtol * abs(golden)
```
- `atol`: absolute tolerance, allowing a fixed-size error, mainly used when the baseline is close to zero.
- `rtol`: relative tolerance; `0.001` means 0.1%, and `0.1` means 10%.
For example, with `golden=2`, `atol=1e-5`, and `rtol=0.1`, the allowed absolute error is `0.20001`. Tolerance configuration lives in `test_suite/base_suite.py`.
CPU requires exact step-by-step numerical match; NPU uses approximate comparison.

## Model Generation

For quick end-to-end validation of new features or PRs, you can use a small randomly initialized model: when the YAML does not provide a model path and `MODEL_ARGS` is configured, `gen_init_checkpoint.py` obtains the corresponding model class from the TorchTurbo registry, builds the model on CPU according to the specified structure, and saves the weights. Initialization uses `TRAIN_ARGS.seed`. Once the model configuration, seed, and dependency environment are fixed, the exact same initial weights can be regenerated deterministically.
The core function for building the small model is shown below:
```python
def build_cpu_model(model_cls: type, config: Any, engine_config: Any, seed: int) -> Any:
    import torch

    torch.manual_seed(seed)
    with (
        model_cls.init_context(config, engine_config=engine_config),
        torch.device("cpu"),
    ):
        model = model_cls._from_config(config)
    return model
```
This reuses the model's own initialization flow to create real weights on CPU in float32 precision, without distributed sharding.

## test_cases

### Case Directories and YAML

Cases are grouped by `<model>/<scenario>`, for example `qwen3_5_moe/sft_2npu/`. Each directory contains a YAML and the golden values for the corresponding platform.
```yaml
UPDATE_GOLDEN: false

MODEL_ARGS:
  model_type: qwen3_5_moe
  text_config:
    hidden_size: 128
    num_hidden_layers: 2
    layer_types:
      - linear_attention
      - full_attention
    head_dim: 32
    ...
TRAIN_ARGS:
  model: null
  template: qwen3_5_nothink
  finetuning_type: full
  flash_attn: fa2
  max_steps: 4
  ...
ENGINE_CONFIG:
  backend: fsdp2
  mixed_precision: bf16
  parallel_plan:
    sp_size: 1
    ep_size: 1
  ...
LAUNCH_ARGS:
  nproc_per_node: 2
  nnodes: 1
  node_rank: 0
  master_addr: 127.0.0.1
  master_port: 29500
ENV_VARS:
  TOKENIZERS_PARALLELISM: 'false'
  HF_HUB_OFFLINE: '1'
  HF_DATASETS_OFFLINE: '1'
  HCCL_CONNECT_TIMEOUT: '7200'
  HCCL_EXEC_TIMEOUT: '7200'
  ...
```
The specific configuration fields are as follows:

| YAML field | Purpose |
| --- | --- |
| `MODEL_ARGS` | Structural parameters for random model initialization; keep as `{}` when loading an existing model |
| `TRAIN_ARGS` | Arguments passed to the training framework: model, tokenizer, steps, optimizer, etc. |
| `ENGINE_CONFIG` | TorchTurbo configuration YAML: SP/EP, activation recomputation, chunked loss, etc. |
| `LAUNCH_ARGS` | torchrun arguments: number of nodes, processes per node, node rank, and communication port |
| `ENV_VARS` | Environment variables used by the case |
| `UPDATE_GOLDEN` | Whether to update the golden value with this successful run |

### base_suite.py

Each Python file in `test_suite` defines a set of test cases, i.e. a suite. You can organize different suites for CI/CD nightly or weekly jobs, or by platform or model, and select the current base case set with `--suite base_suite`.
Taking `qwen3_5_moe/sft_2npu` as an example:
```python
TestCaseSpec(
    test_name="qwen3_5_moe/sft_2npu",
    test_descr="Qwen3.5-MoE VL-template SFT on 2 NPUs",
    framework="llamafactory",
    mode="train",
    test_type="regular",
    compare=True,
    metrics={
        "loss": {"atol": 1.0e-5, "rtol": 1.0e-3},
        "grad_norm": {"atol": 1.0e-5, "rtol": 1.0e-3},
    },
)
```

| Spec field | Purpose |
| --- | --- |
| `test_name` / `test_descr` | Case directory and runtime description |
| `framework` / `mode` | Training framework and execution mode; currently mode only supports `train` |
| `test_type` | Where the initial model or training state comes from; see the next section |
| `platform` | Platform required by the case |
| `compare` / `metrics` | Whether to compare metrics, and the atol and rtol of each metric |

When adding a new case, create the directory and YAML, then add it to the corresponding suite.

### The Three Existing Cases

| Case | Initial model and data | Training setup |
| --- | --- | --- |
| `qwen3_5_moe/sft_2cpu` | Self-built small Qwen model; simple dataset in `assets` | Swift, 2 CPU ranks, fp32, 10 steps |
| `qwen3_5_moe/sft_2npu` | Self-built small Qwen model; simple dataset in `assets` | LF, 2 NPUs, bf16, 10 steps |
| `bailing_v3/sft_16npu` | Real Bailing tiny model; real science dataset | Swift, single node with 16 NPUs, bf16, 10 steps |

## Test Modes

`test_type` mainly configures the test method; see the functional tests feature in Megatron-LM for details:

| Type | What is verified |
| --- | --- |
| `regular` | Train from a randomly initialized model and compare with golden values; current cases do not set a model path |
| `frozen-start` | Start a new training run from the weights of a specified checkpoint and compare with golden values |
| `ckpt-resume` | Save an intermediate checkpoint of the current run and verify that resuming matches the second half of continuous training |
| `frozen-resume` | Resume from a fixed historical checkpoint to check cross-version resume behavior |
| `checkpoint-consistency` | Compare numerical results of checkpoints saved under different parallel configurations to check consistency |
| `release` | Run longer training to check convergence trends and long-term stability |

**Currently only `regular` and `frozen-start` are supported.** The other types will be developed later.

## Running Tests

All commands below are run from the **TorchTurbo root directory**.

| Argument | Meaning |
| --- | --- |
| `--suite` | Suite module name, currently `base_suite` |
| `--platform` | Select `cpu` or `npu` cases |
| `--test_name` | Exact case name; defaults to `all`, which runs all cases for that platform |

### CPU

You need to prepare the CPU runtime environment yourself:
```bash
bash tests/integration_tests/run_tests.sh --suite base_suite --platform cpu --test_name qwen3_5_moe/sft_2cpu
```

### NPU

The script automatically calls `scripts/runs/<model>/install_*_deps.sh` in the repository to install dependencies.

#### Bailing single node with 16 cards:

(The `bailing_v3/sft_16npu` case requires you to prepare the model and data yourself; `/models/Ling-3.0-tiny` and `/datasets/AM-Thinking-v1-Distilled/science.jsonl` in the configuration are example paths. After changing the model weights or data, you need to regenerate and confirm the golden values.)

Command:
```bash
bash tests/integration_tests/run_tests.sh --suite base_suite --platform npu --test_name bailing_v3/sft_16npu
```
After the golden value comparison passes, it prints `Regression passed` to indicate that the numerical comparison passed.

## Current Development Status

### CPU Support and Initialization Consistency

This branch makes a few temporary source changes to support CPU execution and weight generation:

- CPU uses eager attention; NPU/CUDA keeps the FlashAttention path.
- Provides native CPU implementations for `causal_conv1d` and the gated delta rule.
- Explicitly initializes Bailing KDA's `dt_bias` to zero, eliminating initial weight differences during small-model generation caused by uninitialized weights.

### Mode Support and Future Extensions

Numerical regression for SFT with both random small models and specified models is currently working. The following can be added later:

- `ckpt-resume` / `frozen-resume`: verify recovery of the model, optimizer, scheduler, and training step count.
- `checkpoint-consistency`: verify state consistency across different parallel scales or save formats.
- Other features as needed.
