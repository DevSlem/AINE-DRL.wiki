## Overview

**REINFORCE** is a simple and basic policy gradient method based on Monte Carlo (MC) method. Differnt from value-based method, it has a simple idea: **policy is function**!

REINFORCE has below features:

* policy-based
* Monte Carlo (MC) method
* on-policy
* offline
* simple
* inefficent
* no bias, high variance

Since REINFORCE is MC method, it computes return $G_t$ which is used to update policy parameters. It must wait to update parameters until an episode is terminated to compute return $G_t$. 

REINFORCE high variance can be reduced using baseline $b(s)$. It's called **REINFORCE with Baseline**. REINFORCE agent uses $G_t - b(s)$ instead of just $G_t$, and baseline $b(s)$ is the average of returns.

You can see implementation details in [reinforce](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/reinforce).

## Configuration

It has only simple hyperparameters, so you don't need to know deeply reinforcement learning. 

> REINFORCE only works when `num_envs` = `1`.

> Note if the setting has default value, you can skip it.

|Setting|Description|
|---|---|
|`gamma`|(default = `0.99`) discount factor|
|`entropy_coef`|(default = `0.001`) entropy multiplier used to compute loss. It adjusts exploration/exploitation balance.|
|`grad_clip_max_norm`|(default = `None`) maximum norm for the gradient clipping|

### Example

YAML example:

```yaml
num_envs: 1
REINFORCE:
  gamma: 0.99
  entropy_coef: 0.001
  grad_clip_max_norm: 5.0
```

See sample configuration in [cartpole_v1_reinforce.yaml](https://github.com/DevSlem/AINE-DRL/blob/main/config/samples/cartpole_v1_reinforce.yaml).

Python example:

```python
import aine_drl

num_envs = 1
config = aine_drl.REINFORCEConfig(
    gamma=0.99,
    entropy_coef=0.001,
    grad_clip_max_norm=5.0
)
```