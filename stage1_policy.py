"""Stage 1: a policy network that outputs action probabilities, and sampling from it.

Shapes used throughout:
    state          -> 8 numbers
    logits         -> 4 raw scores, one per action (not probabilities yet)
    probs          -> 4 probabilities that sum to 1 (softmax of logits)
    action         -> one integer in {0, 1, 2, 3}
    log_prob       -> log of the probability of the sampled action
"""
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym


class Policy(nn.Module):
    def __init__(self, state_size=8, action_size=4, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, action_size),          # outputs logits, no softmax yet
        )

    def forward(self, state):
        logits = self.net(state)
        return torch.distributions.Categorical(logits=logits)   # softmax + sampling in one object


def act(policy, state):
    """Sample one action and return it with its log probability."""
    state_t = torch.as_tensor(state, dtype=torch.float32)    # numpy array -> tensor, shape [8]
    dist = policy(state_t)
    action = dist.sample()                                  # random, but weighted by probs
    log_prob = dist.log_prob(action)                        # log of that action's probability
    return action.item(), log_prob


if __name__ == "__main__":
    torch.manual_seed(0)
    env = gym.make("LunarLander-v3")
    policy = Policy()
    state, _ = env.reset(seed=0)

    # 1. Probabilities for one state
    with torch.no_grad():
        probs = policy(torch.as_tensor(state, dtype=torch.float32)).probs
    print("Probabilities for the first state:", [round(p, 3) for p in probs.tolist()])
    print("Sum of probabilities:", round(probs.sum().item(), 3))

    # 2. Sample 2000 actions from that same state and count them
    counts = np.zeros(4, dtype=int)
    for _ in range(2000):
        a, _ = act(policy, state)
        counts[a] += 1
    print("Sampled action counts (out of 2000):", counts.tolist())
    print("Sampled frequencies:              ", (counts / 2000).round(3).tolist())

    # 3. The stored log_prob matches the probability of the action taken
    a, logp = act(policy, state)
    print(f"Action {a}: probability {probs[a].item():.3f}, log_prob {logp.item():.3f}, "
          f"log(probability) {np.log(probs[a].item()):.3f}")
    env.close()
