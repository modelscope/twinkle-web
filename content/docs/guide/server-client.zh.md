---
title: 服务端与客户端
weight: 4
---

Twinkle 提供完整的 HTTP Server/Client 架构，用于将模型部署为服务并远程调用进行训练和推理。

## 核心概念

该架构解耦了**模型托管（Server）**和**训练逻辑（Client）**：

- **服务端**：基于 Ray Serve 部署，托管模型权重，处理 forward/backward、采样和权重管理
- **客户端**：本地运行，处理数据准备、训练循环和超参数配置

```
┌──────────────────┐          HTTP          ┌──────────────────────────┐
│      客户端       │ ◄───────────────────► │          服务端           │
│  ┌────────────┐  │                       │  ┌────────────────────┐  │
│  │  Dataset   │  │      数据 + 命令      │  │      基座模型       │  │
│  │  Template  │  │ ──────────────────►   │  ├────────────────────┤  │
│  │  Optimizer │  │                       │  │ LoRA A │ LoRA B │..│  │
│  └────────────┘  │  ◄──────────────────  │  └────────────────────┘  │
│                  │      梯度 + 指标       │                          │
└──────────────────┘                       └──────────────────────────┘
```

## 两种模型后端

| 后端 | backend | 说明 |
|------|--------------|------|
| **Transformers** | `backend: transformers` | HuggingFace Transformers，适用于大多数场景 |
| **Megatron** | `backend: megatron` | Megatron-LM，用于超大规模模型的高级并行化 |

## 两种客户端模式

| 客户端 | 初始化方式 | 说明 |
|--------|------------|------|
| **Twinkle Client** | `init_twinkle_client` | 原生客户端，将 `from twinkle import` 改为 `from twinkle_client import` |
| **Tinker Client** | `init_tinker_client` | 打补丁到 Tinker SDK，复用现有 Tinker 训练代码 |

### 如何选择

| 场景 | 推荐 |
|------|------|
| 已有 Twinkle 本地代码，想远程化 | Twinkle Client — 只需更改 import |
| 已有 Tinker 代码，想复用 | Tinker Client — 只需初始化补丁 |
| 新项目 | Twinkle Client — API 更简单 |

## 服务端配置

### 基本服务端设置

创建 `server_config.yaml`：

```yaml
# 服务端配置：Ray Serve applications，每个 application 是一个服务组件
proxy_location: EveryNode
trust_remote_code: true

http_options:
  host: 0.0.0.0
  port: 8000

persistence:
  mode: memory                    # memory | redis

applications:
  # 1. 网关：客户端连接、训练运行记录、检查点列表
  - name: server
    route_prefix: /api/v1         # API 前缀（Tinker 兼容）
    import_path: server
    args:
      server_config:
        per_token_model_limit: 3  # 每个 token 最多同时挂载的模型（adapter）数
      supported_models:
        - Qwen/Qwen3.5-4B
    deployments:
      - name: GatewayServer
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
        ray_actor_options:
          num_cpus: 0.1

  # 2. 模型服务：托管基座模型并执行训练
  - name: models-Qwen3.5-4B
    route_prefix: /api/v1/model/Qwen/Qwen3.5-4B
    import_path: model
    args:
      backend: transformers       # transformers | megatron
      model_id: "ms://Qwen/Qwen3.5-4B"
      nproc_per_node: 1           # 每个训练实例的 GPU 进程数
      device_group:
        name: model
        ranks: 1
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 1
      adapter_config:
        adapter_timeout: 30       # 会话心跳超时后释放 adapter（秒）
    deployments:
      - name: ModelManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
        ray_actor_options:
          num_cpus: 0.1

  # 3. 采样服务 / 4. processor 服务：完整配置见 cookbook/client/server
```

启动服务端：

```bash
# 单机：先起 Ray，再用配置启动服务端
ray start --head --port=6379 --num-gpus=1
twinkle-server launch -c server_config.yaml
```

`twinkle-server` 还提供 `check-config`（校验配置）、`print-config`（打印合并后的配置）和清除持久化数据的子命令；配置文件路径也可经 `TWINKLE_SERVER_CONFIG` 传入。

### Megatron 后端

用于超大模型的张量/流水线并行：

```yaml
applications:
  - name: models-Qwen3.8-27B
    route_prefix: /api/v1/model/Qwen/Qwen3.8-27B
    import_path: model
    args:
      backend: megatron                        # Megatron-LM 后端
      model_id: "ms://Qwen/Qwen3.8-27B"
      max_length: 32768
      train_mode: lora
      adapter_config:
        adapter_timeout: 120                   # 会话心跳超时后释放 adapter
        adapter_max_lifetime: 36000           # adapter 最长存活时间（秒）
      max_loras: 3                             # 每个实例同时挂载的 LoRA 数
      min_replicas: 0                          # 启动时不预留训练 GPU
      max_replicas: 2
      idle_timeout_s: 600
      nproc_per_node: 2                        # 每个训练实例两个 worker
      device_group:
        name: model
        ranks: 2
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 1
    deployments:
      - name: ModelManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
        ray_actor_options:
          num_cpus: 0.1
```

## 客户端使用

### Twinkle Client

```python
import os
from peft import LoraConfig
from twinkle_client import init_twinkle_client
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle_client.model import MultiLoraTransformersModel

base_model = 'Qwen/Qwen3.5-4B'

# 初始化客户端 — 连接服务端
client = init_twinkle_client(
    base_url='http://localhost:8000',
    api_key=os.environ.get('API_KEY')
)

# 本地准备数据
dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))
dataset.set_template('Qwen3_5Template', model_id=f'ms://{base_model}', max_length=512)
dataset.map('SelfCognitionProcessor', init_args={'model_name': 'My Model', 'model_author': 'My Team'})
dataset.encode(batched=True)
dataloader = DataLoader(dataset=dataset, batch_size=4)

# 配置模型
model = MultiLoraTransformersModel(model_id=f'ms://{base_model}')
model.add_adapter_to_model('default', LoraConfig(target_modules='all-linear'))
model.set_template('Qwen3_5Template')
model.set_processor('InputProcessor', padding_side='right')
model.set_loss('CrossEntropyLoss')
model.set_optimizer('Adam', lr=1e-4)

# 训练循环
for epoch in range(3):
    for step, batch in enumerate(dataloader):
        model.forward_backward(inputs=batch)
        model.clip_grad_and_step()

    # 每个 epoch 保存检查点
    model.save(name=f'twinkle-epoch-{epoch}', save_optimizer=True)
```

### Tinker Client

兼容现有 Tinker 代码：

```python
import os
from twinkle_client import init_tinker_client

# 打补丁到 Tinker SDK
init_tinker_client()

# 现在可以正常使用 Tinker API
from tinker import ServiceClient, types

service_client = ServiceClient(
    base_url='http://localhost:8000',
    api_key=os.environ.get('API_KEY')
)

training_client = service_client.create_lora_training_client(
    base_model='Qwen/Qwen3.5-4B',
    rank=16
)

# ... 其余 Tinker 训练代码
```

## 推理 / 采样

训练完成后，通过 Tinker 兼容客户端使用你的 LoRA 进行推理：

```python
import os
from tinker import types
from twinkle.data_format import Message, Trajectory
from twinkle.template import Template
from twinkle_client import init_tinker_client

init_tinker_client()
from tinker import ServiceClient

base_model = 'Qwen/Qwen3.5-4B'

service_client = ServiceClient(
    base_url='http://localhost:8000',
    api_key=os.environ.get('API_KEY')
)

# 加载训练好的 LoRA 检查点
sampling_client = service_client.create_sampling_client(
    model_path='twinkle://xxx-Qwen_Qwen3.5-4B-xxx/weights/twinkle-lora-1',
    base_model=base_model
)

# 准备提示词
template = Template(model_id=f'ms://{base_model}')
trajectory = Trajectory(
    messages=[
        Message(role='system', content='You are a helpful assistant'),
        Message(role='user', content='Who are you?'),
    ]
)

input_feature = template.encode(trajectory, add_generation_prompt=True)
prompt = types.ModelInput.from_ints(input_feature['input_ids'].tolist())

# 采样
params = types.SamplingParams(
    max_tokens=128,
    temperature=0.7,
    stop=['\n']
)

future = sampling_client.sample(prompt=prompt, sampling_params=params, num_samples=1)
result = future.result()
for seq in result.sequences:
    print(template.decode(seq.tokens))
```

## Cookbook 示例

完整示例在 `cookbook/client/` 目录：

```text
cookbook/client/
├── server/                         # 服务端配置与启动脚本
│   ├── transformer/                # Transformers 后端：server_config*.yaml、run.sh
│   └── megatron/                   # Megatron 后端：server_config*.yaml、run.sh
├── twinkle/                        # Twinkle Client 示例
│   ├── self_cognition.py           # SFT
│   ├── short_math_grpo.py          # GRPO
│   ├── dpo.py                      # DPO
│   ├── multi_modal.py              # 多模态
│   ├── embedding.py · reranker.py · seq_cls.py   # Embedding / 重排 / 序列分类
│   ├── multi_turn_rollout.py       # 多轮工具调用 rollout
│   └── sample.py                   # 推理
├── tinker/                         # Tinker Client 示例
│   ├── self_cognition.py · lora.py · dpo.py · short_math_grpo.py · multi_modal.py
│   └── sample.py · upload_to_hub.py
├── async_rl/                       # 服务端编排的异步 GRPO 与多轮 rollout
└── swift_model/                    # 经 swift 模型服务接入
```

## 运行

```bash
# 1. 启动服务端（脚本内先起 Ray，再 twinkle-server launch）
bash cookbook/client/server/transformer/run.sh

# 2. 运行客户端（另一个终端；地址与 token 经 TWINKLE_SERVER_URL / TWINKLE_SERVER_TOKEN 传入）
python cookbook/client/tinker/self_cognition.py

# 或 Twinkle Client
python cookbook/client/twinkle/self_cognition.py
```
