# Lunar Lander AI: Reinforcement Learning & Reward Hacking

I trained an AI to land a simulated spacecraft using reinforcement learning — then intentionally gave it a poorly designed reward and watched it learn to exploit the objective instead of landing.

The project explores an important reinforcement-learning problem:

> An AI optimizes the objective you give it, which may not be the objective you actually intended.

## Project Overview

This project uses:

- Python
- Gymnasium LunarLander-v3
- Stable-Baselines3
- PyTorch
- Proximal Policy Optimization (PPO)
- Matplotlib / Pandas

Three PPO agents were trained for approximately 300,000 timesteps each.

### Agent A — Baseline

Uses the original Gymnasium LunarLander reward.

### Agent B — Bad Reward

Adds +1 every frame when the lander is relatively upright and moving slowly.

The intention was to encourage stable landing behavior.

Instead, the agent discovered that remaining alive in a favorable state could generate reward continuously.

This produced reward-hacking behavior.

### Agent C — Fixed Reward

The repeated state bonus was replaced with progress-based reward shaping.

Instead of rewarding the lander simply for being in a good state, the agent receives additional reward for improving its state.

A small time penalty was also introduced to discourage unnecessarily long episodes.

## The Reward-Hacking Experiment

During training, Agent B appeared extremely successful.

Its shaped training reward climbed to approximately 787.

In one observed episode:

- Shaped reward: 915.86
- Episode length: 1,000 steps

However, the episode reached the environment's time limit rather than efficiently completing the intended task.

When the same policy was evaluated using the original Gymnasium reward, its performance collapsed.

## Results

All three agents were evaluated over 100 episodes using the original Gymnasium reward.

| Metric | Baseline | Bad Reward | Fixed Reward |
|---|---:|---:|---:|
| Mean reward | 168.66 | -69.46 | 138.63 |
| Median reward | 228.16 | -64.88 | 195.47 |
| Episodes >= 200 | 65/100 | 0/100 | 43/100 |
| Average episode length | 302.06 | 868.93 | 495.15 |
| Episodes reaching 1,000-step limit | Not recorded | 81/100 | 9/100 |

## Mean Reward

![Mean Reward Comparison](graphs/mean_reward_comparison.png)

## 200-Point Benchmark

![Benchmark Comparison](graphs/benchmark_rate_comparison.png)

## Episode Length

![Episode Length Comparison](graphs/episode_length_comparison.png)

## Reward Distribution

![Reward Distribution](graphs/reward_distribution.png)

## What Happened?

The baseline PPO agent learned useful landing behavior.

The badly shaped reward created an unintended incentive.

Instead of simply learning:

> Land safely.

the agent could effectively learn:

> Stay alive, upright and slow for as long as possible because that keeps generating points.

The result was striking:

81 out of 100 evaluation episodes reached the 1,000-step time limit.

Despite receiving very high shaped rewards during training, the bad-reward policy achieved a mean original reward of only -69.46.

## Fixing the Reward

The third agent replaced persistent state-based bonuses with progress-based shaping.

Instead of receiving points every frame for remaining in a desirable state, additional reward depended on improvement between states.

A small per-step penalty was also introduced.

This reduced time-limit episodes from:

81/100 -> 9/100

and improved mean original reward from:

-69.46 -> 138.63

However, the fixed reward did not outperform the original Gymnasium reward.

The baseline remained the strongest overall policy.

## Key Lesson

Reward shaping is powerful, but more reward engineering does not automatically create better behavior.

A reinforcement-learning agent can become extremely good at maximizing its numerical objective while becoming worse at the task humans actually intended.

The experiment demonstrates why reward design and evaluation against the real objective are critical when developing autonomous agents.

## Project Structure

```text
LunarLanderAI/
|
|-- graphs/
|-- models/
|-- results/
|-- videos/
|
|-- random_lander.py
|-- train_baseline.py
|-- evaluate_baseline.py
|
|-- bad_reward_wrapper.py
|-- train_bad_reward.py
|-- evaluate_bad_reward.py
|
|-- fixed_reward_wrapper.py
|-- train_fixed_reward.py
|-- evaluate_fixed_reward.py
|
|-- create_graphs.py
|-- requirements.txt
|-- README.md
`-- .gitignore
