---
title: Multimodal SFT (VLM)
linkTitle: Multimodal
weight: 90
date: 2026-06-20
---

Vision-language model fine-tuning with image inputs (e.g. LaTeX OCR). The Qwen3.5 family is natively multimodal and `Qwen3_5Template` handles text and images alike.

[View full source →](https://github.com/modelscope/twinkle/blob/main/cookbook/mm/fsdp2.py)

```python
import twinkle
from twinkle import DeviceMesh
from twinkle.data_format import Trajectory, Message
from twinkle.dataloader import DataLoader
from twinkle.dataset import LazyDataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import Preprocessor

device_mesh = DeviceMesh.from_sizes(fsdp_size=None, dp_size=2)  # fsdp_size=None: no sharding per process
twinkle.initialize(mode='local', global_device_mesh=device_mesh)

class LatexOCRProcessor(Preprocessor):
    def __call__(self, rows):
        rows = self.map_col_to_row(rows)
        rows = [self.preprocess(row) for row in rows]
        return self.map_row_to_col(rows)

    def preprocess(self, row) -> Trajectory:
        return Trajectory(messages=[
            # The '<image>' placeholder maps to the images list one-to-one
            Message(role='user', content='<image>Using LaTeX to perform OCR on the image.', images=[row['image']]),
            Message(role='assistant', content=row['text']),
        ])

dataset = LazyDataset(dataset_meta=DatasetMeta('ms://AI-ModelScope/LaTeX_OCR', data_slice=range(2000)))
dataset.map(LatexOCRProcessor())
dataset.set_template('Qwen3_5Template', model_id='ms://Qwen/Qwen3.5-4B', max_length=8192)
dataloader = DataLoader(dataset=dataset, batch_size=2)

model = TransformersModel(model_id='ms://Qwen/Qwen3.5-4B')
model.set_optimizer('AdamW', lr=1e-4)
for batch in dataloader:
    model.forward_backward(inputs=batch)
    model.clip_grad_and_step()
model.save('last-checkpoint', output_dir='./output/mm', adapter_name='default', save_optimizer=True)
```
