---
title: SFT — Transformers FSDP2
linkTitle: SFT (FSDP2)
weight: 20
date: 2026-05-05
---

使用 FSDP2 分片 + Muon 优化器的 LoRA 监督微调。

[查看完整源码 →](https://github.com/modelscope/twinkle/blob/main/cookbook/transformers/fsdp2.py)

```python
import twinkle
from peft import LoraConfig
from torch.optim import Muon  # PyTorch 2.9+
from twinkle import DeviceMesh
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.kernel import kernelize
from twinkle.model import TransformersModel
from twinkle.preprocessor import SelfCognitionProcessor

# 训练配置是脚本顶部的常量
FSDP_SIZE, DP_SIZE, MODE = 2, 4, 'local'
MODEL_ID, DATASET_ID = 'ms://Qwen/Qwen3.5-4B', 'ms://swift/self-cognition'
BATCH_SIZE, LEARNING_RATE = 8, 1e-4
LORA_CONFIG = {'target_modules': 'all-linear', 'r': 8, 'lora_alpha': 32, 'lora_dropout': 0.05}

device_mesh = DeviceMesh.from_sizes(fsdp_size=FSDP_SIZE, dp_size=DP_SIZE)
twinkle.initialize(mode=MODE, global_device_mesh=device_mesh)

dataset = Dataset(dataset_meta=DatasetMeta(DATASET_ID, data_slice=range(1000)))
dataset.set_template('Qwen3_5Template', model_id=MODEL_ID, max_length=8192)
dataset.map(SelfCognitionProcessor('twinkle大模型', 'ModelScope社区'))
dataset.encode()
dataloader = DataLoader(dataset=dataset, batch_size=BATCH_SIZE)

model = TransformersModel(model_id=MODEL_ID)
model = kernelize(model)  # 按设备应用融合算子（NPU 默认走 CANN + FLA 链）
model.add_adapter_to_model('default', LoraConfig(**LORA_CONFIG), gradient_accumulation_steps=2)
# Muon 对 2D 权重做 Newton-Schulz 正交化；adjust_lr_fn='match_rms_adamw' 让 AdamW 调好的 lr 直接复用
model.set_optimizer(optimizer_cls=Muon, lr=LEARNING_RATE, adjust_lr_fn='match_rms_adamw')
model.set_lr_scheduler(scheduler_cls='CosineWarmupScheduler', num_warmup_steps=5, num_training_steps=len(dataloader))

for batch in dataloader:
    model.forward_backward(inputs=batch)
    model.clip_grad_and_step()

model.save('last-checkpoint', output_dir='./output/fsdp2', adapter_name='default', save_optimizer=True)
```
