## Overview

**Advantage Actor-Critic (A2C)** is a simple and basic actor-critic method. Differnt from [REINFORCE](https://github.com/DevSlem/AINE-DRL/wiki/REINFORCE), it has a simple idea: instead of computing return $G_t$, estimate state value $V(s)$ and *bootstrapping*! A2C use advantage function $A(s,a) = Q(s,a) - V(s)$ to update policy parameters. $Q(s,a)$ is action value, $V(s)$ is state value.

A2C has below features:

* policy-based
* Temporal Difference (TD) method
* on-policy
* online
* simple

Since A2C is TD method, you don't need to wait to update parameters until an episode is terminated. You can do online and batch learning.

You can see implementation details in [a2c](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/a2c).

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
|`lam`|(default = `0.95`) regularization parameter which controls the balanace of Generalized Advantage Estimation (GAE) between bias and variance|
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