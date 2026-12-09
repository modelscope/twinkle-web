---
title: Shell Launch (torchrun)
linkTitle: Shell Launch
weight: 10
date: 2026-05-01
---

The torchrun launcher for standard multi-GPU local training (cookbook recipes keep their config in constants at the top of each script, not CLI arguments):

```bash
#!/bin/sh
set -eu
# Edit the training config in the constants at the top of fsdp2.py
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    torchrun --nproc_per_node=8 "$(dirname "$0")/fsdp2.py"
```

[View full source →](https://github.com/modelscope/twinkle/blob/main/cookbook/transformers/fsdp2.sh)
