---
title: 多轮 RL (OpenEnv)
linkTitle: 多轮 RL
weight: 70
date: 2026-06-08
---

多轮 GRPO + 交互式环境 — Agent 通过 tool call 与环境交互，从 episode reward 中学习。

[查看完整源码 →](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/multi_turn/multi_turn_grpo.py)

```python
import twinkle
from twinkle import DeviceMesh, DeviceGroup
from twinkle.advantage import GRPOAdvantage
from twinkle.data_format import SamplingParams
from twinkle.model import TransformersModel
from twinkle.sampler import vLLMSampler
from twinkle_agentic.envs import OpenEnvClient
from twinkle_agentic.rollout.multi_turn import MultiTurnRollout

MODEL_ID = 'ms://Qwen/Qwen3.5-4B'
MODEL_GPUS, SAMPLER_GPUS = 4, 4

device_groups = [
    DeviceGroup(name='model', ranks=list(range(MODEL_GPUS)), device_type='GPU'),
    DeviceGroup(name='sampler', ranks=list(range(MODEL_GPUS, MODEL_GPUS + SAMPLER_GPUS)), device_type='GPU'),
]
twinkle.initialize(mode='ray', nproc_per_node=8, groups=device_groups)

model = TransformersModel(model_id=MODEL_ID, remote_group='model')
sampler = vLLMSampler(model_id=MODEL_ID, remote_group='sampler')

# 现行 API：env 以单一实例传入，rollout 按每条轨迹的 episode_id 开 env session；工具由 env.tools() 声明
env = OpenEnvClient(env_name='coding_env', base_url='http://localhost:8000')


def score_episode(trajectory, env, episode_id):
    # session 关闭前执行；返回值并入 trajectory['episode_end'] 与 RolloutStatus.extra
    return {'accuracy': grade(trajectory)}


rollout = MultiTurnRollout(
    sampler=sampler,
    sampling_params=SamplingParams(max_tokens=2048),
    max_turns=6,
    env=env,
    on_episode_end=score_episode,
)

for step in range(1000):
    trajectories = prepare_trajectories(n=BATCH_SIZE * 8)  # 构建初始 trajectory 字典（prompt + 每条唯一 episode_id）
    all_trajectories = rollout(trajectories)               # 模型发 tool call，env 返回观测，直到结束或 max_turns
    # 环境奖励：episode 结束时 rollout 调 env.close(episode_id)，其返回值写入该轨迹的 rewards.env
    rewards = [t['rewards'].get('env', 0.0) for t in all_trajectories]
    advantages = GRPOAdvantage()(rewards, num_generations=8, scale='group')
    model.forward_backward(inputs=all_trajectories, advantages=advantages)
    model.clip_grad_and_step()
```
