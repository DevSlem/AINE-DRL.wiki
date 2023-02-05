## Overview

**Recurrent PPO RND** is the combined version of **Recurrent PPO** and **[Random Network Distillation (RND)](https://arxiv.org/abs/1810.12894)**. RND is helpful for exploration. Exploration-exploitation tradeoff dilemma or balance is one of the main problems in Reinforcement Learning (RL). This algorithm also uses recurrent layer so that it's especially effective to [Partially Observable Markov Decision Process (POMDP)](https://en.wikipedia.org/wiki/Partially_observable_Markov_decision_process). You can see why it's effective in [Recurrent Policy Gradients](https://people.idsia.ch/~juergen/joa2009.pdf).  

Its features almost same as [Recurrent PPO](https://github.com/DevSlem/AINE-DRL/wiki/Recurrent-PPO). You can see implementation details in [ppo](https://github.com/DevSlem/AINE-DRL/tree/main/aine_drl/agent/ppo).

> Note that it should be tested in many baseline environments.

## Configuration

It has a lot of complex hyperparameters. You need to understand about PPO and recurrent layer and RND. When you don't know well about them, use default values.

> Note if the setting has default value, you can skip it.

|Setting|Description|
|---|---|
|`training_freq`|training frequency which is the number of time steps to gather experiences|
|`epoch`|number of using total experiences to update parameters at each training frequency|
|`sequence_length`|sequence length of recurrent network when training. trajectory is split by `sequence_length` unit. a value of `8` or greater are typically recommended.|
|`num_sequences_per_step`|number of sequences per train step, which are selected randomly|
|`padding_value`|(default = `0`) pad sequences to the value for the same `sequence_length`|
|`extrinsic_gamma`|(default = `0.99`) discount factor of extrinsic reward $\gamma_E$|
|`intrinsic_gamma`|(default = `0.99`) discount factor of intrinsic reward $\gamma_I$|
|`extrinsic_adv_coef`|(default = `1.0`) multiplier to extrinsic advantage|
|`intrinsic_adv_coef`|(default = `1.0`) multiplier to intrinsic advantage
|`lam`|(default = `0.95`) regularization parameter which controls the balanace of Generalized Advantage Estimation (GAE) between bias and variance|
|`epsilon_clip`|(default = `0.2`) clipping the probability ratio $\dfrac{\pi_{\text{new}}}{\pi_{\text{old}}}$ to $[1-\epsilon, 1+\epsilon]$|
|`value_loss_coef`|(default = `0.5`) state value loss (critic loss) multiplier|
|`entropy_coef`|(default = `0.001`) entropy multiplier used to compute loss. It adjusts exploration/exploitation balance.|
|`exp_proportion_for_predictor`|(default = `0.25`) proportion of experience used for training predictor to keep the effective batch size|
|`pre_normalization_step`|(default = `None`) number of initial steps for initializing both observation and hidden state normalization. `None` means no normalization, so you need to set any positive integer value when you want to do.|
|`obs_norm_clip_range`|(default = `(-5.0, 5.0)`) observation normalization clipping range (min, max)|
|`hidden_state_norm_clip_range`|(default = `(-5.0, 5.0)`) hidden state normalization clipping range (min, max)|
|`grad_clip_max_norm`|(default = `None`) maximum norm for the gradient clipping|

### Example

YAML example:

```yaml
RecurrentPPORND:
  training_freq: 256
  epoch: 4
  sequence_length: 8
  num_sequences_per_step: 16
  padding_value: 0
  extrinsic_gamma: 0.99
  intrinsic_gamma: 0.99
  extrinsic_adv_coef: 1.0
  intrinsic_adv_coef: 1.0
  lam: 0.95
  epsilon_clip: 0.2
  value_loss_coef: 0.2
  entropy_coef: 0.001
  exp_proportion_for_predictor: 0.25
  pre_normalization_step: 25
  obs_norm_clip_range: [-5.0, 5.0]
  hidden_state_norm_clip_range: [-5.0, 5.0]
  grad_clip_max_norm: 5.0
```

You can also set values in the python script.

Python example:

```python
import aine_drl

config = aine_drl.RecurrentPPORNDConfig(
    training_freq=256,
    epoch=4,
    sequence_length=8,
    num_sequences_per_step=16,
    padding_value=0,
    extrinsic_gamma=0.99,
    intrinsic_gamma=0.99,
    extrinsic_adv_coef=1.0,
    intrinsic_adv_coef=1.0,
    lam=0.95,
    epsilon_clip=0.2,
    value_loss_coef=0.2,
    entropy_coef=0.001,
    exp_proportion_for_predictor=0.25,
    pre_normalization_step=25,
    obs_norm_clip_range=(-5.0, 5.0),
    hidden_state_norm_clip_range=(-5.0, 5.0),
    grad_clip_max_norm=5.0
)
```