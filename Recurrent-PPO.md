## Overview

**Recurrent PPO** is modified **PPO** for recurrent layer like [LSTM](https://en.wikipedia.org/wiki/Long_short-term_memory), [GRU](https://en.wikipedia.org/wiki/Gated_recurrent_unit). It's especially effective to [Partially Observable Markov Decision Process (POMDP)](https://en.wikipedia.org/wiki/Partially_observable_Markov_decision_process). You can see why it's effective in [Recurrent Policy Gradients](https://people.idsia.ch/~juergen/joa2009.pdf).  

Its features almost same as [Naive PPO](https://github.com/DevSlem/AINE-DRL/wiki/PPO). You can see implementation details in [ppo](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/ppo).

> Note that it should be improved its performance at least as I think.

## Configuration

It has more complex hyperparameters. You need to understand about PPO and recurrent layer. When you don't know well about both of them, use default values.

> Note if the setting has default value, you can skip it.

|Setting|Description|
|---|---|
|`training_freq`|training frequency which is the number of time steps to gather experiences|
|`epoch`|number of using total experiences to update parameters at each training frequency|
|`sequence_length`|sequence length of recurrent network when training. trajectory is split by `sequence_length` unit. a value of `8` or greater are typically recommended.|
|`num_sequences_per_step`|number of sequences per train step, which are selected randomly|
|`padding_value`|(default = `0`) pad sequences to the value for the same `sequence_length`|
|`gamma`|(default = `0.99`) discount factor $\gamma$|
|`lam`|(default = `0.95`) regularization parameter which controls the balanace of Generalized Advantage Estimation (GAE) between bias and variance|
|`epsilon_clip`|(default = `0.2`) clipping the probability ratio $\dfrac{\pi_{\text{new}}}{\pi_{\text{old}}}$ to $[1-\epsilon, 1+\epsilon]$|
|`value_loss_coef`|(default = `0.5`) state value loss (critic loss) multiplier|
|`entropy_coef`|(default = `0.001`) entropy multiplier used to compute loss. It adjusts exploration/exploitation balance.|
|`grad_clip_max_norm`|(default = `None`) maximum norm for the gradient clipping|

### Example

YAML example:

```yaml
RecurrentPPO:
  training_freq: 256
  epoch: 4
  sequence_length: 8
  num_sequences_per_step: 16
  padding_value: 0
  gamma: 0.99
  lam: 0.95
  epsilon_clip: 0.2
  value_loss_coef: 0.2
  entropy_coef: 0.001
  grad_clip_max_norm: 5.0
```

You can also set values in the python script.

Python example:

```python
import aine_drl

config = aine_drl.RecurrentPPOConfig(
    training_freq=256,
    epoch=4,
    sequence_length=8,
    num_sequences_per_step=16,
    padding_value=0,
    gamma=0.99,
    lam=0.95,
    epsilon_clip=0.2,
    value_loss_coef=0.2,
    entropy_coef=0.001,
    grad_clip_max_norm=5.0
)
```