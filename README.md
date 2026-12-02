# Rocket Landing PPO

Learning PPO by building it from scratch in PyTorch and training it to land a rocket on
Gymnasium's LunarLander-v3 (8-number state, 4 discrete actions: do nothing, left engine, main engine, right engine).
Environment: `~/pytorch-env` (PyTorch, Gymnasium with Box2D, matplotlib).

## Stages
1. Policy network and sampling
2. Value network and advantages (GAE)
3. The clipped objective
4. The full training loop
5. Experiments (3 seeds each)
6. Optional: continuous thrust (LunarLanderContinuous)
