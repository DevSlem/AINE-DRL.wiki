## Overview

**Double DQN** is a value-based off-policy TD method. It estimates action value $Q(s,a)$ and use it to policy (e.g., $\epsilon$-greedy policy). Double DQN is improved version of DQN. It uses Double Q-learning idea in a tabular setting so that it reduces the observed overestimations. See details in [Deep Reinforcement Learning with Double Q-learning](https://arxiv.org/abs/1509.06461).

Double DQN has below features:

* value-based
* Temporal Difference (TD) method
* off-policy
* online

You can see implementation details in [dqn](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/dqn).

## Configuration

> Note if the setting has default value, you can skip it.

### Common

|Setting|Description|
|---|---|
|`num_envs`|number of environments where you simulate|

### Double DQN

|Setting|Description|
|---|---|
|`training_freq`|training frequency which is the number of time steps to gather experiences|
|`batch_size`|size of experience batch from experience replay|
|`capacity`|number of experineces to be stored in experience replay|
|`epoch`|number of parameters update when reached to `training_freq`|
|`gamma`|(default = `0.99`) discount factor $\gamma$|
|`replace_freq`|(default = `None`) freqeuncy which totally replaces target network with update network
|`polyak_ratio`|(default = `None`) smooth replace multiplier. `polyak_ratio` $p$ must be $0 < p \leq 1$
|`grad_clip_max_norm`|(default = `None`) maximum norm for the gradient clipping|

If both `replace_freq` and `polyak_ratio` are `None`, it uses `replace_freq` as `1`. If both of them are set any value, it uses `replace_freq`.

### Example

You can use multiple formats. AINE-DRL provides YAML format.

YAML example:

```yaml
num_envs: 3
DoubleDQN:
  training_freq: 16
  batch_size: 128
  capacity: 1000
  epoch: 3
  gamma: 0.99
  replace_freq: 12
  polyak_ratio: null
  grad_clip_max_norm: 5.0
```

See sample configuration in [cartpole_v1_double_dqn.yaml](https://github.com/DevSlem/AINE-DRL/blob/main/config/cartpole_v1_double_dqn.yaml)

You can also set values in the python script.

Python example:

```python
import aine_drl

num_envs = 3
config = aine_drl.DoubleDQNConfig(
    training_freq=16,
    batch_size=128,
    capacity=1000,
    epoch=3,
    gamma=0.99,
    replace_freq=12,
    polyak_ratio=None,
    grad_clip_max_norm=5.0
)
```