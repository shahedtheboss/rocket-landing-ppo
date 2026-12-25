# Rocket Landing with PPO

Building Proximal Policy Optimization from scratch in PyTorch, one tested piece at a time, to land a rocket in Gymnasium's `LunarLander-v3`.

![A lander descending to a pad between two flags](assets/lander.svg)

*The flight above uses real LunarLander physics, but it is flown by the hand-written pilot that ships with Gymnasium. No agent in this repo has learned to land yet. A trained agent will replace it.*

## Status: in progress

| Stage | What it adds | State |
| --- | --- | --- |
| 0 | Agent and environment loop, random pilot as the baseline | Done |
| 1 | Policy network and action sampling | Done |
| 2 | Value network and GAE advantages, checked by hand | Done |
| 3 | The clipped objective | Next |
| 4 | The full training loop | Planned |
| 5 | Experiments with 3 seeds each | Planned |
| 6 | Optional: continuous thrust (`LunarLanderContinuous`) | Planned |

There are no training results yet. When there are, they will be reported over several seeds, not from the best run.

## The problem

At every step the agent sees 8 numbers: position, velocity, angle, angular velocity, and whether each leg touches the ground. It picks one of 4 actions: do nothing, or fire the left, main or right engine. An average score of 200 or more is the usual mark for solving it. A random pilot scores far below zero.

## How it works so far

**Policy.** Two hidden layers of 64 units with Tanh turn the state into 4 logits. Actions are sampled from the resulting probabilities, and the log probability of each action is kept, because PPO needs it to compare the new policy with the old one.

**Value network.** The same shape with a single output, `V(s)`: the expected discounted return from a state.

**Advantages.** Generalized Advantage Estimation, computed backwards over an episode with `gamma = 0.99` and `lambda = 0.95`:

```
delta_t = r_t + gamma * V(s_t+1) * (1 - done_t) - V(s_t)
A_t     = delta_t + gamma * lambda * (1 - done_t) * A_t+1
```

`stage2_value.py` checks this against cases small enough to work out on paper. With all values at 0 and `lambda = 1`, advantages must equal discounted returns. With `lambda = 0`, they must equal the one-step TD error.

**Next: the clipped objective.** With `ratio = pi_new(a|s) / pi_old(a|s)`:

```
L = mean( min( ratio * A, clip(ratio, 1 - eps, 1 + eps) * A ) )
```

Clipping removes the reward for moving the policy too far in a single update.

## Run it

```bash
pip install torch numpy "gymnasium[box2d]"
```

```bash
python stage0_random_pilot.py
```

```bash
python stage1_policy.py
```

```bash
python stage2_value.py
```

Tested with Python 3.10, PyTorch 2.14 and Gymnasium 1.4. Stage 2 should end with:

```
Case A advantages: [2.71, 1.9, 1.0] expected [2.71, 1.9, 1.0]
Case B advantage: 1.22 expected 1.22
All checks passed.
```

## References

- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), 2015
- [Gymnasium LunarLander documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

## Author

Md. Shahdath Hussain · [Portfolio](https://shahdath-hussain.lovable.app) · [Other reinforcement learning work](https://github.com/shahedtheboss/turtle-bot-research)
