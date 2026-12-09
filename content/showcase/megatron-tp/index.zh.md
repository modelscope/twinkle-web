---
title: Megatron 张量并行训练
linkTitle: Megatron TP
weight: 30
date: 2026-05-10
---

通过 Megatron 后端进行张量并行训练 — 适用于单卡放不下的大模型。

[查看完整源码 →](https://github.com/modelscope/twinkle/blob/main/cookbook/megatron/tp.py)

```python
import twinkle
from peft import LoraConfig
from twinkle import DeviceMesh
from twinkle.dataloader import DataLoader
from twinkle.dataset import Dataset, DatasetMeta
from twinkle.model import MegatronModel
from twinkle.preprocessor import SelfCognitionProcessor

# TP=2, PP=2, CP=2, DP=1
device_mesh = DeviceMesh.from_sizes(dp_size=1, tp_size=2, pp_size=2, cp_size=2)
twinkle.initialize(mode='local', global_device_mesh=device_mesh)

dataset = Dataset(dataset_meta=DatasetMeta('ms://swift/self-cognition', data_slice=range(1000)))
dataset.set_template('Template', model_id='ms://Qwen/Qwen3-4B')
dataset.map(SelfCognitionProcessor('twinkle大模型', 'ModelScope社区'))
dataset.encode()
dataloader = DataLoader(dataset=dataset, batch_size=8)

model = MegatronModel(model_id='ms://Qwen/Qwen3-4B')
model.add_adapter_to_model('default', LoraConfig(target_modules='all-linear', r=8, lora_alpha=32))
model.set_optimizer(optimizer_cls='default', lr=1e-4)  # 'default' = Megatron 内置优化器
model.set_lr_scheduler(scheduler_cls='default', lr_warmup_steps=0, lr_decay_steps=len(dataloader))

for batch in dataloader:
    model.forward_backward(inputs=batch)
    model.clip_grad_and_step()

model.save('last-checkpoint', output_dir='./output/megatron_tp', adapter_name='default', save_optimizer=True)
```
