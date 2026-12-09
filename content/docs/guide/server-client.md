---
title: Server & Client
weight: 4
---

Twinkle provides a complete HTTP Server/Client architecture for deploying models as services and remotely calling them for training and inference.

## Core Concepts

The architecture decouples **model hosting (Server)** and **training logic (Client)**:

- **Server**: Deployed with Ray Serve, hosts model weights and handles forward/backward, sampling, and weight management
- **Client**: Runs locally, handles data preparation, training loop, and hyperparameter configuration

```
┌──────────────────┐          HTTP          ┌──────────────────────────┐
│      Client      │ ◄───────────────────► │         Server           │
│  ┌────────────┐  │                       │  ┌────────────────────┐  │
│  │  Dataset   │  │     Data + Commands   │  │    Base Model      │  │
│  │  Template  │  │ ──────────────────►   │  ├────────────────────┤  │
│  │  Optimizer │  │                       │  │ LoRA A │ LoRA B │..│  │
│  └────────────┘  │  ◄──────────────────  │  └────────────────────┘  │
│                  │     Gradients + Metrics│                          │
└──────────────────┘                       └──────────────────────────┘
```

## Two Model Backends

| Backend | backend | Description |
|---------|--------------|-------------|
| **Transformers** | `backend: transformers` | HuggingFace Transformers, suitable for most scenarios |
| **Megatron** | `backend: megatron` | Megatron-LM, for ultra-large-scale models with advanced parallelization |

## Two Client Modes

| Client | Initialization | Description |
|--------|----------------|-------------|
| **Twinkle Client** | `init_twinkle_client` | Native client, change `from twinkle import` to `from twinkle_client import` |
| **Tinker Client** | `init_tinker_client` | Patches Tinker SDK, reuse existing Tinker training code |

### How to Choose

| Scenario | Recommendation |
|----------|----------------|
| Existing Twinkle local code, want remote | Twinkle Client — just change imports |
| Existing Tinker code, want to reuse | Tinker Client — only need init patch |
| New project | Twinkle Client — simpler API |

## Server Configuration

### Basic Server Setup

Create `server_config.yaml`:

```yaml
# Server config: Ray Serve applications; each application is one service component
proxy_location: EveryNode
trust_remote_code: true

http_options:
  host: 0.0.0.0
  port: 8000

persistence:
  mode: memory                    # memory | redis

applications:
  # 1. Gateway: client connections, training-run records, checkpoint listing
  - name: server
    route_prefix: /api/v1         # API prefix (Tinker-compatible)
    import_path: server
    args:
      server_config:
        per_token_model_limit: 3  # Max models (adapters) mounted per token
      supported_models:
        - Qwen/Qwen3.5-4B
    deployments:
      - name: GatewayServer
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
        ray_actor_options:
          num_cpus: 0.1

  # 2. Model service: hosts the base model and runs training
  - name: models-Qwen3.5-4B
    route_prefix: /api/v1/model/Qwen/Qwen3.5-4B
    import_path: model
    args:
      backend: transformers       # transformers | megatron
      model_id: "ms://Qwen/Qwen3.5-4B"
      nproc_per_node: 1           # GPU processes per training instance
      device_group:
        name: model
        ranks: 1
        device_type: cuda
      device_mesh:
        device_type: cuda
        dp_size: 1
      adapter_config:
        adapter_timeout: 30       # Release the adapter after this many heartbeat-less seconds
    deployments:
      - name: ModelManagement
        autoscaling_config:
          min_replicas: 1
          max_replicas: 1
        ray_actor_options:
          num_cpus: 0.1

  # 3. Sampler service / 4. processor service: see cookbook/client/server for full configs
```

Start the server:

```bash
# Single node: start Ray first, then launch the server from the config
ray start --head --port=6379 --num-gpus=1
twinkle-server launch -c server_config.yaml
```

`twinkle-server` also provides `check-config` (validate the config), `print-config` (print the merged config) and a subcommand to clear persisted data; the config path can also be passed via `TWINKLE_SERVER_CONFIG`.

### Megatron Backend

For tensor / pipeline parallelism on very large models:

```yaml
applications:
  - name: models-Qwen3.8-27B
    route_prefix: /api/v1/model/Qwen/Qwen3.8-27B
    import_path: model
    args:
      backend: megatron                        # Megatron-LM backend
      model_id: "ms://Qwen/Qwen3.8-27B"
      max_length: 32768
      train_mode: lora
      adapter_config:
        adapter_timeout: 120                   # Release the adapter after this many heartbeat-less seconds
        adapter_max_lifetime: 36000           # Max adapter lifetime in seconds
      max_loras: 3                             # LoRAs mounted per instance
      min_replicas: 0                          # Do not reserve training GPUs at startup
      max_replicas: 2
      idle_timeout_s: 600
      nproc_per_node: 2                        # Two workers per training instance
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

## Client Usage

### Twinkle Client

```python
import os
from peft import LoraConfig
from twinkle_client import init_twinkle_client
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle_client.model import MultiLoraTransformersModel

base_model = 'Qwen/Qwen3.5-4B'

# Initialize client — connect to server
client = init_twinkle_client(
    base_url='http://localhost:8000',
    api_key=os.environ.get('API_KEY')
)

# Prepare data locally
dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(500)))
dataset.set_template('Qwen3_5Template', model_id=f'ms://{base_model}', max_length=512)
dataset.map('SelfCognitionProcessor', init_args={'model_name': 'My Model', 'model_author': 'My Team'})
dataset.encode(batched=True)
dataloader = DataLoader(dataset=dataset, batch_size=4)

# Configure model
model = MultiLoraTransformersModel(model_id=f'ms://{base_model}')
model.add_adapter_to_model('default', LoraConfig(target_modules='all-linear'))
model.set_template('Qwen3_5Template')
model.set_processor('InputProcessor', padding_side='right')
model.set_loss('CrossEntropyLoss')
model.set_optimizer('Adam', lr=1e-4)

# Training loop
for epoch in range(3):
    for step, batch in enumerate(dataloader):
        model.forward_backward(inputs=batch)
        model.clip_grad_and_step()

    # Save checkpoint after each epoch
    model.save(name=f'twinkle-epoch-{epoch}', save_optimizer=True)
```

### Tinker Client

For compatibility with existing Tinker code:

```python
import os
from twinkle_client import init_tinker_client

# Patch Tinker SDK
init_tinker_client()

# Now use Tinker API as usual
from tinker import ServiceClient, types

service_client = ServiceClient(
    base_url='http://localhost:8000',
    api_key=os.environ.get('API_KEY')
)

training_client = service_client.create_lora_training_client(
    base_model='Qwen/Qwen3.5-4B',
    rank=16
)

# ... rest of Tinker training code
```

## Inference / Sampling

After training, use your LoRA for inference via the Tinker-compatible client:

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

# Load trained LoRA checkpoint
sampling_client = service_client.create_sampling_client(
    model_path='twinkle://xxx-Qwen_Qwen3.5-4B-xxx/weights/twinkle-lora-1',
    base_model=base_model
)

# Prepare prompt
template = Template(model_id=f'ms://{base_model}')
trajectory = Trajectory(
    messages=[
        Message(role='system', content='You are a helpful assistant'),
        Message(role='user', content='Who are you?'),
    ]
)

input_feature = template.encode(trajectory, add_generation_prompt=True)
prompt = types.ModelInput.from_ints(input_feature['input_ids'].tolist())

# Sample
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

## Cookbook Examples

Complete examples in `cookbook/client/`:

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

## Running

```bash
# 1. Start the server (the script starts Ray, then runs twinkle-server launch)
bash cookbook/client/server/transformer/run.sh

# 2. Run a client (another terminal; address and token come from TWINKLE_SERVER_URL / TWINKLE_SERVER_TOKEN)
python cookbook/client/tinker/self_cognition.py

# Or the Twinkle Client
python cookbook/client/twinkle/self_cognition.py
```
