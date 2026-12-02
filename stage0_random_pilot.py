"""Stage 0: the agent-environment loop, with a pilot that picks actions at random.

No learning here. The goal is to see what the environment gives us (state, reward, done)
and what a pilot with no skill scores. Every later stage is built on this loop.
"""
import gymnasium as gym

env = gym.make("LunarLander-v3")
print("State has", env.observation_space.shape[0], "numbers")
print("Actions:", env.action_space.n, "(0 nothing, 1 left engine, 2 main engine, 3 right engine)")

state, info = env.reset(seed=0)          # start a new episode; state is an array of 8 numbers
print("First state:", [round(float(x), 3) for x in state])

episode_scores = []
for episode in range(5):
    state, info = env.reset(seed=episode)
    total_reward, steps = 0.0, 0
    while True:
        action = env.action_space.sample()                                 # random pilot
        state, reward, terminated, truncated, info = env.step(action)      # one tick of the world
        total_reward += reward
        steps += 1
        if terminated or truncated:       # landed, crashed, flew away, or hit the time limit
            break
    episode_scores.append(total_reward)
    print(f"Episode {episode}: {steps:3d} steps, score {total_reward:7.1f}")

print("Average score of the random pilot:", round(sum(episode_scores) / len(episode_scores), 1))
env.close()
