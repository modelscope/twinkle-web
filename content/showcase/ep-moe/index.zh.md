---
title: EP + MoE (DeepSeek V4 / Qwen3.5 MoE)
linkTitle: EP + MoE
weight: 40
date: 2026-05-18
---

专家并行 + FSDP2，适用于 DeepSeek V4、Qwen3.5 MoE 等 MoE 模型。

[查看完整源码 →](https://github.com/modelscope/twinkle/blob/main/cookbook/transformers/ep_fsdp2_lora_deepseek_v4.py)

```python
import os
import twinkle
from peft import LoraConfig
from twinkle import DeviceMesh, Platform
from twinkle.model import TransformersModel

# 专家并行度默认跟随 world size；DeepSeek-V4 用专用模板 DeepseekV4Template
FSDP_SIZE = int(os.environ.get('WORLD_SIZE', '64'))
DP_SIZE, EP_SIZE, MODE = 1, int(os.environ.get('WORLD_SIZE', '64')), 'local'
MODEL_ID, TEMPLATE_CLS = 'ms://deepseek-ai/DeepSeek-V4-Flash-bf16', 'DeepseekV4Template'

device_mesh = DeviceMesh.from_sizes(
    fsdp_size=FSDP_SIZE, dp_size=DP_SIZE, ep_size=EP_SIZE,  # ep_size 开启专家并行
    device_type=Platform.get_platform().device_prefix())
twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)

model = TransformersModel(
    model_id=MODEL_ID, device_mesh=device_mesh,
    strategy='native_fsdp', memory_efficient_init=True,
    fsdp_config={'expert_parallel': {'enabled': True, 'router_dtype': 'fp32', 'keep_router_logits': False}},
)
model.add_adapter_to_model('default', LoraConfig(target_modules='all-linear', r=8, lora_alpha=32))
model.set_optimizer('AdamW', lr=1e-4, foreach=False)

# ... 标准训练循环（同 SFT 示例）
```
