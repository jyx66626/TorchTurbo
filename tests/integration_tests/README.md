# 集成测试：端到端正确性验证

为 CI/CD 提供端到端训练正确性验证：支持在 CPU 上构建随机初始化小模型快速验证训练流程，也支持在 NPU 真实环境中验证分布式训练场景，并通过与基准 Golden Value 对比检查数值回归。

## 关键文件结构

```text
tests/integration_tests/
├── run_test.py                     # Python 命令行入口
├── test_suite/
│   ├── test_suite.py               # TestCase、TestSuite、用例列表
│   └── workflow.py                 # IntegrationTestWorkflow（完整测试工作流）
├── scripts/
│   ├── checkpoint_generator.py     # 在 CPU 上确定性生成小模型权重
│   └── metrics_comparer.py         # Metrics指标提取与对比
├── assets/
│   ├── tokenizer/                  # 供小模型使用的 tokenizer、processor 等配置
│   └── sft_test/                   # 供小模型使用的数据集
└── test_cases/<model>/<case>/
    ├── config.yaml                 # 用例的训练配置
    └── golden_values_<platform>.json
```

运行流程：`run_test.py` 根据命令行参数加载指定的 `TestSuite`（`--suite`）或单个 `TestCase`（`--case`），交由 `test_suite/workflow.py` 中的 `IntegrationTestWorkflow` 执行。对于每个用例，工作流通过 `CaseConfig` 读取 `test_cases/<path>/config.yaml`；当 `TRAIN_ARGS` 中未配置模型路径时，调用 `CheckpointGenerator` 在 CPU 上确定性生成初始模型权重；随后通过 `torch.distributed.run` 拉起对应训练框架；训练完成后在进程内直接调用 `MetricsComparer.compare_run(...)` 从本次 TensorBoard 日志提取逐步 `loss` 与 `grad_norm`，与黄金基线对比或按配置更新基线。

## 数值验证

### Golden Value

Golden Value 是一次经确认的成功训练所记录的参考指标。`MetricsComparer` 从 TensorBoard 提取每个训练 step 的 `loss` 与 `grad_norm` 并保存为 JSON。
Golden Value 存放在用例 YAML 所在目录，按平台分别命名为 `golden_values_cpu.json` 和 `golden_values_npu.json`。

### Golden Value 配置开关

| 开关配置 | 行为 |
| --- | --- |
| `UPDATE_GOLDEN: false`，`TestCase.compare=True` | 与现有基准逐 step 对比，任一步超差即失败 |
| `UPDATE_GOLDEN: true` | 将本次采集的指标原子写入为新基准，不执行旧基准回归对比 |
| `UPDATE_GOLDEN: false`，`TestCase.compare=False` | 仅运行训练，跳过指标对比 |

建立基准后，请将 YAML 中的 `UPDATE_GOLDEN` 改回 `false`，并在 `TestCase` 中保持 `compare=True`。

### atol / rtol

数值对比采用绝对容差与相对容差组合判定，每一步需满足：
```text
abs(actual - golden) <= atol + rtol * abs(golden)
```
- `atol`：绝对容差，允许固定大小的误差，主要用于基准值接近 0 的情况。
- `rtol`：相对容差，`0.001` 表示 0.1%，`0.1` 表示 10%。

例如当 `golden=2`、`atol=1e-5`、`rtol=0.1` 时，允许的最大绝对误差为 `0.20001`。容差通过 `test_suite/test_suite.py` 中 `TestCase.metrics` 的 `Metrics` 与 `MetricTolerance` 配置。
CPU 场景要求逐步精确一致（`atol=0.0, rtol=0.0`）；NPU 场景采用近似容差对比。

## 小模型生成

为了快速端到端验证新特性或 PR，可以使用随机初始化的小模型：当 `TRAIN_ARGS` 中未配置模型路径且配置了 `MODEL_ARGS` 时，`CheckpointGenerator`（`scripts/checkpoint_generator.py`）从 TorchTurbo 注册表获取对应模型类，将词表大小与特殊 token ID 和本地 tokenizer 对齐，在 CPU 上按配置结构初始化模型，并保存为未分片的 Hugging Face 格式权重（含 `model.safetensors.index.json`）。初始化使用 `TRAIN_ARGS.seed`，在模型配置、随机种子和依赖环境固定的前提下，每次都会确定性地生成完全一致的初始权重。

`CheckpointGenerator._init_cpu_model` 的核心初始化逻辑如下：
```python
def _init_cpu_model(
    self,
    model_cls: type,
    config: Any,
    engine_config: Any,
    seed: int,
) -> nn.Module:
    import torch

    torch.manual_seed(seed)
    with (
        model_cls.init_context(config, engine_config=engine_config),
        torch.device("cpu"),
    ):
        model = model_cls._from_config(config)
    return model
```
该逻辑复用模型自身的 `TurboModel.init_context` 初始化流程，在 CPU 上以 float32 精度构造真实权重，不经过分布式分片。

## test_cases

### 用例目录与 YAML

用例按 `<model>/<scenario>` 组织，例如 `qwen3_5_moe/sft_2npu/`。每个目录包含一份 `config.yaml` 以及对应平台的 `golden_values_<platform>.json`：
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
  max_steps: 10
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

各字段说明如下：

| YAML 字段 | 用途 |
| --- | --- |
| `MODEL_ARGS` | 随机初始化小模型的结构参数；加载已有权重时保持为 `{}` |
| `TRAIN_ARGS` | 传给训练框架的参数：模型路径、tokenizer、步数、优化器等 |
| `ENGINE_CONFIG` | TorchTurbo 引擎配置：SP/EP、重计算、chunked loss、MTP 等 |
| `LAUNCH_ARGS` | `torch.distributed.run` 启动参数：节点数、每节点进程数、端口等 |
| `ENV_VARS` | 传给训练子进程的环境变量 |
| `UPDATE_GOLDEN` | 是否使用本次成功运行的结果更新黄金基线 |

### test_suite/test_suite.py

`test_suite/test_suite.py` 定义了 `TestCase`、`TestSuite` 和套件注册表。不同的测试套件（如默认套件、nightly、weekly 等）都在该文件中通过用例列表 + `register_suite(TestSuite(name=..., cases=...))` 注册：

```python
DEFAULT_SUITE_CASES: list[TestCase] = [
    TestCase(
        name="qwen3_5_moe_sft_2npu",
        descr="Qwen3.5-MoE VL-template SFT on 2 NPUs",
        path="qwen3_5_moe/sft_2npu",
        framework="llamafactory",
        mode="train",
        test_type="regular",
        platform="npu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
            grad_norm=MetricTolerance(atol=1.0e-5, rtol=1.0e-3),
        ),
    ),
    TestCase(
        name="qwen3_5_moe_sft_2cpu",
        descr="Qwen3.5-MoE VL-template SFT on 2 CPU ranks",
        path="qwen3_5_moe/sft_2cpu",
        framework="swift",
        mode="train",
        test_type="regular",
        platform="cpu",
        compare=True,
        metrics=Metrics(
            loss=MetricTolerance(atol=0.0, rtol=0.0),
            grad_norm=MetricTolerance(atol=0.0, rtol=0.0),
        ),
    ),
    # ...
]

register_suite(TestSuite(name="default_suite", cases=DEFAULT_SUITE_CASES))
```

`TestSuite` 字段说明：

| 字段 | 说明 |
| --- | --- |
| `name` | 套件唯一名称，供命令行 `--suite` 指定 |
| `cases` | 该套件包含的 `TestCase` 列表 |

`TestCase` 字段说明：

| 字段 | 说明 |
| --- | --- |
| `name` | 用例唯一名称，供命令行 `--case` 单独运行 |
| `descr` | 运行时打印的简要描述 |
| `path` | 用例在 `test_cases/` 下的相对目录（如 `qwen3_5_moe/sft_2npu`） |
| `framework` | 训练框架（`swift` 或 `llamafactory`） |
| `mode` | 执行模式（当前支持 `train`） |
| `test_type` | 测试类型（如 `regular`、`frozen-start`，详见下节） |
| `platform` | 目标运行平台（`cpu` 或 `npu`） |
| `compare` | 是否执行黄金基线数值对比 |
| `metrics` | 对比指标配置（`Metrics` + `MetricTolerance(atol, rtol)`） |

新增用例时，在 `test_cases/` 下创建对应目录与 `config.yaml`，再向 `test_suite/test_suite.py` 中对应套件的用例列表追加一条 `TestCase` 即可。

### 现有三个用例

| 用例名（`name`） | 目录（`test_cases/<path>`） | 初始模型与数据 | 训练配置 |
| --- | --- | --- | --- |
| `qwen3_5_moe_sft_2cpu` | `qwen3_5_moe/sft_2cpu` | 自建小 Qwen 模型；`assets` 内置精简数据集 | Swift，2 进程 CPU，fp32，10 steps |
| `qwen3_5_moe_sft_2npu` | `qwen3_5_moe/sft_2npu` | 自建小 Qwen 模型；`assets` 内置精简数据集 | LLaMA-Factory，2 卡 NPU，bf16，10 steps |
| `bailing_v3_sft_16npu` | `bailing_v3/sft_16npu` | 真实 Bailing tiny 模型；真实科学数据集 | Swift，单机 16 卡 NPU，bf16，10 steps |

## 测试模式

`test_type` 用于区分测试方法（参考 Megatron-LM functional tests）：

| 类型 | 验证内容 |
| --- | --- |
| `regular` | 常规 SFT 训练并与 golden 对比；不指定模型路径时自动在 CPU 生成随机小模型 |
| `frozen-start` | 必须从指定已有 checkpoint 权重开始新一轮训练并与 golden 对比 |
| `ckpt-resume` | 训练中途保存 checkpoint 并续训，验证与连续训练后半段一致 |
| `frozen-resume` | 从固定历史 checkpoint 续训，验证跨版本恢复兼容性 |
| `checkpoint-consistency` | 对比不同并行切分或保存格式下 checkpoint 的数值一致性 |
| `release` | 跑更长步数检查收敛趋势与长期稳定性 |

**目前仅支持 `regular` 和 `frozen-start`**，其余模式后续逐步补充。

## 运行测试

以下命令均在 **TorchTurbo 仓库根目录** 下直接执行（无需额外的 `.sh` 包装脚本或手动设置 `PYTHONPATH`）。按套件运行时指定 `--suite` 和 `--platform`；按单个用例调试时直接指定 `--case` 即可。

| 参数 | 说明 |
| --- | --- |
| `--suite` | 运行指定套件中匹配 `--platform` 的全部用例（与 `--case` 互斥，需配合 `--platform`） |
| `--case` | 直接运行单个指定用例（与 `--suite` 互斥） |
| `--platform` | 目标平台（`cpu` 或 `npu`）；使用 `--suite` 时必选，使用 `--case` 时可选校验 |

### 按套件运行

```bash
# 运行 default_suite 下全部 NPU 用例
python tests/integration_tests/run_test.py --suite default_suite --platform npu
```

### 运行单个用例

#### CPU

需自行准备好 CPU 运行环境：

```bash
python tests/integration_tests/run_test.py --case qwen3_5_moe_sft_2cpu --platform cpu
```

#### NPU

`IntegrationTestWorkflow` 会自动调用仓库中 `scripts/runs/<model>/install_*_deps.sh` 安装框架依赖。

`bailing_v3_sft_16npu` 需自行准备模型与数据，`config.yaml` 中的 `/models/Ling-3.0-tiny` 和 `/datasets/AM-Thinking-v1-Distilled/science.jsonl` 为示例路径；替换权重或数据后需重新生成并确认 golden 值。

```bash
python tests/integration_tests/run_test.py --case bailing_v3_sft_16npu --platform npu
```

数值回归通过后会输出 `Regression passed`。

## 当前开发状态

### CPU 适配与初始化一致性

当前分支为支持 CPU 执行和确定性权重初始化做了以下源码改动：

- CPU 环境使用 eager attention；NPU / CUDA 保持 FlashAttention 路径。
- 为 `causal_conv1d` 和 `gated_delta_rule` 提供了纯 PyTorch 的 CPU 参考实现。
- 显式将 Bailing KDA 的 `dt_bias` 初始化为零，避免未初始化参数导致小模型生成权重不一致。

### 模式支持与后续规划

目前随机小模型与指定模型的 SFT 数值回归已跑通，后续可按需扩展：

- `ckpt-resume` / `frozen-resume`：验证模型、优化器、调度器及训练步数恢复。
- `checkpoint-consistency`：验证不同并行规模或保存格式之间的状态一致性。
- 其他按需补充的测试能力。
