"""Stage 2: a value network V(s) and GAE advantages.

Shapes used throughout:
    state        -> 8 numbers
    value V(s)   -> 1 number (expected discounted return from this state)
    rewards      -> [T]   one reward per step of an episode
    values       -> [T+1] V(s_0)..V(s_T); the last one bootstraps the final state
    dones        -> [T]   1 if the episode ended after that step, else 0
    advantages   -> [T]   one advantage per step

GAE recursion (backwards over the episode):
    delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
"""
import numpy as np
import torch
import torch.nn as nn


class ValueNet(nn.Module):
    def __init__(self, state_size=8, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),                    # one output: the state's value
        )

    def forward(self, state):
        return self.net(state).squeeze(-1)           # [..., 1] -> [...]


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Return (advantages, returns) for one episode, both shape [T]."""
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    T = len(rewards)
    advantages = np.zeros(T)
    gae = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * values[t + 1] * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        advantages[t] = gae
    returns = advantages + values[:-1]               # regression target for ValueNet
    return advantages, returns


if __name__ == "__main__":
    torch.manual_seed(0)

    # 1. Shape check: one state in, one number out
    vnet = ValueNet()
    v = vnet(torch.zeros(8))
    print("ValueNet output shape for one state:", tuple(v.shape))

    # 2. Hand-checkable case: all values 0, lam = 1 -> advantages are discounted returns.
    #    Episode of 3 steps, reward 1 each, ends after the last step.
    #    Expected: A2 = 1, A1 = 1 + 0.9*1 = 1.9, A0 = 1 + 0.9*1.9 = 2.71
    adv, ret = compute_gae(rewards=[1, 1, 1], values=[0, 0, 0, 0],
                           dones=[0, 0, 1], gamma=0.9, lam=1.0)
    print("Case A advantages:", np.round(adv, 4).tolist(), "expected [2.71, 1.9, 1.0]")
    assert np.allclose(adv, [2.71, 1.9, 1.0])

    # 3. One TD error by hand: r=1, V(s_t)=0.5, V(s_t+1)=0.8, gamma=0.9, not done.
    #    delta = 1 + 0.9*0.8 - 0.5 = 1.22. With lam=0 GAE equals the one-step TD error.
    adv, _ = compute_gae(rewards=[1.0], values=[0.5, 0.8],
                         dones=[0], gamma=0.9, lam=0.0)
    print("Case B advantage:", round(adv[0], 4), "expected 1.22")
    assert np.isclose(adv[0], 1.22)

    # 4. Returns are advantages + values (the targets the value net is trained toward)
    adv, ret = compute_gae(rewards=[1, 1, 1], values=[0.5, 0.5, 0.5, 0.0],
                           dones=[0, 0, 1], gamma=0.9, lam=0.95)
    print("Case C advantages:", np.round(adv, 4).tolist())
    print("Case C returns:   ", np.round(ret, 4).tolist())
    print("All checks passed.")
