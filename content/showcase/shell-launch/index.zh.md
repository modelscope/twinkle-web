---
title: Shell 启动 (torchrun)
linkTitle: Shell 启动
weight: 10
date: 2026-05-01
---

标准多卡本地训练的 torchrun 启动方式（cookbook 的训练配置写在各脚本顶部的常量里，不走命令行参数）：

```bash
#!/bin/sh
set -eu
# 训练配置直接改 fsdp2.py 顶部的常量
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    torchrun --nproc_per_node=8 "$(dirname "$0")/fsdp2.py"
```

[查看完整源码 →](https://github.com/modelscope/twinkle/blob/main/cookbook/transformers/fsdp2.sh)
