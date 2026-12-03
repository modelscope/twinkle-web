---
title: Multi-Turn RL (OpenEnv)
linkTitle: Multi-Turn RL
weight: 70
date: 2026-06-08
---

Multi-turn GRPO with interactive environments — the agent takes actions via tool calls and learns from episode rewards.

[View full source →](https://github.com/modelscope/twinkle/blob/main/cookbook/rl/multi_turn/multi_turn_grpo.py)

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

# Current API: a single env instance is passed in and the rollout opens one env session per trajectory episode_id; tools come from env.tools()
env = OpenEnvClient(env_name='coding_env', base_url='http://localhost:8000')


def score_episode(trajectory, env, episode_id):
    # Runs before the session closes; the return value lands in trajectory['episode_end'] and RolloutStatus.extra
    return {'accuracy': grade(trajectory)}


rollout = MultiTurnRollout(
    sampler=sampler,
    sampling_params=SamplingParams(max_tokens=2048),
    max_turns=6,
    env=env,
    on_episode_end=score_episode,
)

for step in range(1000):
    trajectories = prepare_trajectories(n=BATCH_SIZE * 8)  # Build the initial trajectory dicts (prompt + a unique episode_id each)
    all_trajectories = rollout(trajectories)               # The model emits tool calls, the env returns observations, until done or max_turns
    # Env reward: at episode end the rollout calls env.close(episode_id); its return value lands in the trajectory's rewards.env
    rewards = [t['rewards'].get('env', 0.0) for t in all_trajectories]
    advantages = GRPOAdvantage()(rewards, num_generations=8, scale='group')
    model.forward_backward(inputs=all_trajectories, advantages=advantages)
    model.clip_grad_and_step()
```
