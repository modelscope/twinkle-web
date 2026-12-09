---
title: SFT — Transformers FSDP2
linkTitle: SFT (FSDP2)
weight: 20
date: 2026-05-05
---

LoRA supervised fine-tuning with FSDP2 sharding and the Muon optimizer.

[View full source →](https://github.com/modelscope/twinkle/blob/main/cookbook/transformers/fsdp2.py)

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

# Training config lives in constants at the top of the script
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
model = kernelize(model)  # Apply fused kernels per device (NPU defaults to the CANN + FLA chain)
model.add_adapter_to_model('default', LoraConfig(**LORA_CONFIG), gradient_accumulation_steps=2)
# Muon applies Newton-Schulz orthogonalization to 2D weights; adjust_lr_fn='match_rms_adamw' lets the AdamW-tuned lr be reused as is
model.set_optimizer(optimizer_cls=Muon, lr=LEARNING_RATE, adjust_lr_fn='match_rms_adamw')
model.set_lr_scheduler(scheduler_cls='CosineWarmupScheduler', num_warmup_steps=5, num_training_steps=len(dataloader))

for batch in dataloader:
    model.forward_backward(inputs=batch)
    model.clip_grad_and_step()

model.save('last-checkpoint', output_dir='./output/fsdp2', adapter_name='default', save_optimizer=True)
```
