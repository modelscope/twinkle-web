---
title: 多模态 SFT (VLM)
linkTitle: 多模态
weight: 90
date: 2026-06-20
---

视觉语言模型微调，支持图片输入（如 LaTeX OCR）；Qwen3.5 系列原生多模态，`Qwen3_5Template` 同时处理文本与图像。

[查看完整源码 →](https://github.com/modelscope/twinkle/blob/main/cookbook/mm/fsdp2.py)

```python
import twinkle
from twinkle import DeviceMesh
from twinkle.data_format import Trajectory, Message
from twinkle.dataloader import DataLoader
from twinkle.dataset import LazyDataset, DatasetMeta
from twinkle.model import TransformersModel
from twinkle.preprocessor import Preprocessor

device_mesh = DeviceMesh.from_sizes(fsdp_size=None, dp_size=2)  # fsdp_size=None：单进程不分片
twinkle.initialize(mode='local', global_device_mesh=device_mesh)

class LatexOCRProcessor(Preprocessor):
    def __call__(self, rows):
        rows = self.map_col_to_row(rows)
        rows = [self.preprocess(row) for row in rows]
        return self.map_row_to_col(rows)

    def preprocess(self, row) -> Trajectory:
        return Trajectory(messages=[
            # '<image>' 占位符与 images 列表一一对应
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
