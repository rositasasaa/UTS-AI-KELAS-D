"""
DQN manual implementation (PyTorch) for SimpleRocketEnv
- Replay Buffer
- Q-network (MLP)
- Target network
- Bellman update
- Epsilon-greedy with decay
- Training loop + periodic evaluation + save model + plot learning curve
- Reward dirubah supaya mendarat di target
"""

import os
import random
import time
from collections import deque, namedtuple

import numpy as np
import matplotlib.pyplot as plt

try:
    import gym
except ImportError:
    import gymnasium as gym

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ---------------------------
# Config / Hyperparameters
# ---------------------------
ENV_ID = None
SAVE_DIR = "checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)
MODEL_PATH = os.path.join(SAVE_DIR, "dqn_simple_rocket.pth")
PLOT_PATH = os.path.join(SAVE_DIR, "learning_curve.png")

SEED = 42
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 32
BUFFER_SIZE = 10_000
MIN_REPLAY_SIZE = 500
TOTAL_TIMESTEPS = 200_000  # lebih banyak supaya policy stabil
TARGET_UPDATE_FREQ = 500
TRAIN_FREQ = 1
EVAL_EVERY = 2000
EVAL_EPISODES = 3

EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 70_000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRINT_EVERY = 500

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

# ---------------------------
# Utils
# ---------------------------
def flatten_state(state):
    if isinstance(state, dict):
        parts = [np.array(v, dtype=np.float32).flatten() for v in state.values()]
        return np.concatenate(parts)
    elif isinstance(state, (list, tuple)):
        parts = [np.array(v, dtype=np.float32).flatten() for v in state]
        return np.concatenate(parts)
    else:
        return np.array(state, dtype=np.float32).flatten()

def linear_eps(step, start=EPS_START, end=EPS_END, decay=EPS_DECAY):
    if step >= decay:
        return end
    else:
        return start + (end - start) * (step / decay)

def set_seed(env, seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    except Exception:
        pass

# ---------------------------
# Replay Buffer
# ---------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states = torch.tensor(np.array([b.state for b in batch]), dtype=torch.float32, device=DEVICE)
        actions = torch.tensor([int(b.action) for b in batch], dtype=torch.int64, device=DEVICE).unsqueeze(1)
        rewards = torch.tensor([b.reward for b in batch], dtype=torch.float32, device=DEVICE).unsqueeze(1)
        next_states = torch.tensor(np.array([b.next_state for b in batch]), dtype=torch.float32, device=DEVICE)
        dones = torch.tensor([b.done for b in batch], dtype=torch.float32, device=DEVICE).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)

# ---------------------------
# Q-Network
# ---------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_sizes=(256, 256)):
        super().__init__()
        layers = []
        input_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ---------------------------
# Training loop
# ---------------------------
def train():
    global ENV_ID
    # Load custom rocket env
    import importlib.util, sys
    env_path = os.path.join(os.path.dirname(__file__), "rocket_env.py")
    spec = importlib.util.spec_from_file_location("rocket_env", env_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rocket_env"] = mod
    spec.loader.exec_module(mod)
    env = mod.SimpleRocketEnv(mode="train")
    eval_env = mod.SimpleRocketEnv(mode="train")

    set_seed(env, SEED)

    obs_sample = flatten_state(env.reset()[0])
    obs_dim = obs_sample.shape[0]
    action_dim = env.action_space.n

    policy_net = QNetwork(obs_dim, action_dim).to(DEVICE)
    target_net = QNetwork(obs_dim, action_dim).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    replay = ReplayBuffer(BUFFER_SIZE)

    # --- Warmup replay buffer ---
    state = flatten_state(env.reset()[0])
    for _ in range(MIN_REPLAY_SIZE):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay.push(state, action, reward, flatten_state(next_state), done)
        state = flatten_state(env.reset()[0]) if done else flatten_state(next_state)

    all_rewards = []
    losses = []
    episode_reward = 0
    episode = 0
    state = flatten_state(env.reset()[0])
    step_count = 0

    while step_count < TOTAL_TIMESTEPS:
        eps = linear_eps(step_count)
        if random.random() < eps:
            action = env.action_space.sample()
        else:
            st = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                qvals = policy_net(st)
                action = int(torch.argmax(qvals, dim=1).item())

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # --- Reward baru: bonus landing tepat di target ---
        tx, ty = env.target_pos
        x, y = env.state[0]*env._normalizer()[0], env.state[1]*env._normalizer()[1]
        dx, dy = x - tx, y - ty
        dist = np.sqrt(dx**2 + dy**2)
        if done and y <= env.floor_y:
            reward += max(0, 1.0 - dist / env.target_w) * 10.0  # bonus landing tepat
            if dist <= env.target_w / 2:
                done = True  # terminate episode langsung saat sukses

        replay.push(state, action, reward, flatten_state(next_state), done)
        episode_reward += reward
        step_count += 1

        if len(replay) >= BATCH_SIZE:
            states_b, actions_b, rewards_b, next_states_b, dones_b = replay.sample(BATCH_SIZE)
            q_values = policy_net(states_b).gather(1, actions_b)
            with torch.no_grad():
                next_q = target_net(next_states_b)
                max_next_q, _ = next_q.max(dim=1, keepdim=True)
                target_q = rewards_b + GAMMA * max_next_q * (1.0 - dones_b)
            loss = F.mse_loss(q_values, target_q)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10.0)
            optimizer.step()
            losses.append(loss.item())

        if step_count % TARGET_UPDATE_FREQ == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if done:
            all_rewards.append(episode_reward)
            episode_reward = 0
            episode += 1
            state = flatten_state(env.reset()[0])
        else:
            state = flatten_state(next_state)

        if step_count % EVAL_EVERY == 0:
            print(f"[INFO] Step {step_count}, Recent Avg Reward {np.mean(all_rewards[-10:]) if all_rewards else 0:.2f}")
            torch.save(policy_net.state_dict(), MODEL_PATH)

    # --- Training selesai ---
    torch.save(policy_net.state_dict(), MODEL_PATH)
    print(f"[DONE] Model saved to {MODEL_PATH}")

    try:
        plt.figure(figsize=(8,5))
        plt.plot(all_rewards)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("DQN Training - SimpleRocketEnv")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(PLOT_PATH)
        print(f"Learning curve saved to {PLOT_PATH}")
    except Exception as e:
        print("Plot failed:", e)

# ---------------------------
# Play mode
# ---------------------------
def play(model_path=MODEL_PATH, render=True, episodes=5):
    import importlib.util, sys
    env_path = os.path.join(os.path.dirname(__file__), "rocket_env.py")
    spec = importlib.util.spec_from_file_location("rocket_env", env_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rocket_env"] = mod
    spec.loader.exec_module(mod)
    env = mod.SimpleRocketEnv()

    obs_sample = flatten_state(env.reset()[0])
    obs_dim = obs_sample.shape[0]
    action_dim = env.action_space.n

    policy_net = QNetwork(obs_dim, action_dim).to(DEVICE)
    policy_net.load_state_dict(torch.load(model_path, map_location=DEVICE))
    policy_net.eval()

    for ep in range(episodes):
        state = flatten_state(env.reset()[0])
        done = False
        total_r = 0.0
        while not done:
            if render:
                env.render()
            st = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                qvals = policy_net(st)
                action = int(torch.argmax(qvals, dim=1).item())
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = flatten_state(next_state)
            total_r += reward
        print(f"[PLAY] Episode {ep} Reward: {total_r:.2f}")
    env.close()

# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train","play"], default="train")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--use_model", type=str, default=MODEL_PATH, help="Path ke model untuk mode play")
    args = parser.parse_args()

    if args.mode == "train":
        train()
        print("\n✅ Training selesai! Auto-play model...\n")
        play(model_path=args.use_model, render=True, episodes=3)
    else:
        play(model_path=args.use_model, render=True, episodes=5)