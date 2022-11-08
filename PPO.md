## Overview(

**Proximal Policy Optimization (PPO)** is one of the most powerful actor-critic methods. It can stably update policy parameters in trust region using srrogate objective function. See details in [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).

PPO has below features:

* policy-based
* Temporal Difference (TD) method
* online
* batch learning
* powerful
* stable
* general

Since PPO uses [importance sampliing](https://en.wikipedia.org/wiki/Importance_sampling) between $\pi_{\text{old}}$ and $\pi_{\text{new}}$, PPO can reuse $\pi_{\text{old}}$. That is, it can use same experiences multiple times, it provides below things:

* epoch
* mini-batch

You can see implementation details in [ppo](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/ppo).

## Configuration

It has only simple hyperparameters, so you don't need to know deeply reinforcement learning.

> Note if the setting has default value, you can skip it.

### Common

|Setting|Description|
|---|---|
|`num_envs`|number of environments where you simulate|

### A2C

|Setting|Description|
|---|---|
|`training_freq`|training frequency which is the number of time steps to gather experiences|
|`gamma`|(default = `0.99`) discount factor $\gamma$|
|`lam`|(default = `0.95`) lambda $\lambda$ which controls the balanace of GAE between bias and variance|
|`value_loss_coef`|(default = `0.5`) value loss multiplier|
|`entropy_coef`|(default = `0.001`) entropy multiplier used to compute loss. It adjusts exploration/exploitation balance.|
|`grad_clip_max_norm`|(default = `None`) maximum norm for the gradient clipping|

### Example

You can use multiple formats. AINE-DRL provides YAML format.

YAML example:

```yaml
num_envs: 3
A2C:
  training_freq: 16
  gamma: 0.99
  lam: 0.95
  value_loss_coef: 0.5
  entropy_coef: 0.001
  grad_clip_max_norm: 5.0
```

See sample configuration in [cartpole_v1_a2c.yaml](https://github.com/DevSlem/AINE-DRL/blob/main/config/cartpole_v1_a2c.yaml).

You can also set values in the python script.

Python example:

```python
import aine_drl

num_envs = 3
config = aine_drl.A2CConfig(
    training_freq=16,
    gamma=0.99,
    lam=0.95,
    value_loss_coef=0.5,
    entropy_coef=0.001,
    grad_clip_max_norm=5.0
)
```