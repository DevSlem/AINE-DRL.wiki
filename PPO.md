## Overview

**Proximal Policy Optimization (PPO)** is one of the most powerful actor-critic methods. It can stably update policy parameters in trust region using srrogate objective function. See details in [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).

PPO has below features:

* policy-based
* Temporal Difference (TD) method
* on-policy
* online
* powerful
* stable
* general

Since PPO uses [importance sampliing](https://en.wikipedia.org/wiki/Importance_sampling) between $\pi_{\text{old}}$ and $\pi_{\text{new}}$, PPO can reuse $\pi_{\text{old}}$. That is, it can use same experiences multiple times, it provides below things:

* epoch
* mini-batch

You can see implementation details in [ppo](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/ppo).

## Configuration

It has more complex hyperparametes. You need to understand about PPO. When you don't know well about PPO, use default values.

> Note if the setting has default value, you can skip it.

|Setting|Description|
|---|---|
|`training_freq`|training frequency which is the number of time steps to gather experiences|
|`epoch`|number of using total gathered experiences to update parameters at each training frequency|
|`mini_batch_size`|mini-batch size determines how many training steps at each epoch. The number of update at each epoch equals to integer of `num_envs` x `training_freq` / `mini_batch_size`.|
|`gamma`|(default = `0.99`) discount factor $\gamma$|
|`lam`|(default = `0.95`) regularization parameter which controls the balanace of Generalized Advantage Estimation (GAE) between bias and variance|
|`advantage_normalization`|(default = `False`) normalize advantage estimates across single mini batch. It may reduce variance and lead to stability, but does not seem to effect performance much.|
|`epsilon_clip`|(default = `0.2`) clipping the probability ratio $\dfrac{\pi_{\text{new}}}{\pi_{\text{old}}}$ to $[1-\epsilon, 1+\epsilon]$|
|`value_loss_coef`|(default = `0.5`) state value loss (critic loss) multiplier|
|`entropy_coef`|(default = `0.001`) entropy multiplier used to compute loss. It adjusts exploration/exploitation balance.|
|`grad_clip_max_norm`|(default = `None`) maximum norm for the gradient clipping|

### Example

YAML example:

```yaml
PPO:
  training_freq: 16
  epoch: 3
  mini_batch_size: 8
  gamma: 0.99
  lam: 0.95
  advantage_normalization: false
  epsilon_clip: 0.2
  value_loss_coef: 0.5
  entropy_coef: 0.001
  grad_clip_max_norm: 5.0
```

See sample configuration in [cartpole_v1_ppo.yaml](https://github.com/DevSlem/AINE-DRL/blob/main/config/samples/cartpole_v1_ppo.yaml).

Python example:

```python
import aine_drl

config = aine_drl.PPOConfig(
    training_freq=16,
    epoch=3,
    mini_batch_size=8,
    gamma=0.99,
    lam=0.95,
    advantage_normalization=False,
    epsilon_clip=0.2,
    value_loss_coef=0.5,
    entropy_coef=0.001,
    grad_clip_max_norm=5.0
)
```