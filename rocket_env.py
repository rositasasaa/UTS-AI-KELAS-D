import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
import random

class SimpleRocketEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self, render_mode='human', mode='train'):
        super().__init__()
        self.render_mode = render_mode
        self.mode = mode  # "train" atau "play"

        # --- Physics constants ---
        self.dt = 0.025
        self.m = 3.0
        self.g = 9.81
        self.F_main = 400.0
        self.F_side = 200.0

        # --- World ---
        self.screen_w = 960
        self.screen_h = 480
        self.floor_y = 10.0

        # --- Rocket geometry ---
        self.w, self.h = 30.0, 60.0
        self.I = (1 / 12) * self.m * (self.w ** 2 + self.h ** 2)

        # --- Drag ---
        self.b_linear = 0.1
        self.b_angular = 0.05

        # --- Target setup ---
        tx_init = int(random.random() * 500)
        self.target_pos = np.array([300.0 + tx_init, 40.0], np.float32)
        self.target_w, self.target_h = 240.0, 80.0
        self.target_min_x = 300.0
        self.target_max_x = 800.0
        self.target_vx = 50.0

        # --- Launch pad ---
        self.launch_pad_pos = np.array([100.0, 50.0], dtype=np.float32)
        self.pad_w, self.pad_h = 40.0, 40.0

        # --- Gym spaces ---
        high = np.array([
            self.screen_w, self.screen_h,
            np.finfo(np.float32).max, np.finfo(np.float32).max,
            1., 1., np.finfo(np.float32).max,
            self.screen_w, self.screen_h
        ], np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)
        self.action_space = spaces.Discrete(4)

        # --- Rendering setup ---
        self.screen = None
        self.clock = None
        self.font = None
        self.rocket_img = None
        self.target_img = None

        if self.mode == "play":
            self._init_pygame()

        # --- State ---
        self.state = None
        self.last_action = 0
        self.max_steps = 800
        self.step_count = 0

    def _init_pygame(self):
        pygame.init()
        self.screen = pygame.display.set_mode((self.screen_w, self.screen_h))
        pygame.display.set_caption("Simple Rocket Env")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 16)
        base = os.path.dirname(os.path.abspath(__file__)) if 'file_' in globals() else os.getcwd()
        load = lambda fn: pygame.image.load(os.path.join(base, fn)).convert_alpha()
        # If images missing, these lines will raise — keep same behavior as before
        self.rocket_img = pygame.transform.scale(load("rocket.png"), (int(self.w), int(self.h)))
        self.target_img = pygame.transform.scale(load("target.png"), (int(self.target_w), int(self.target_h)))

    def _normalizer(self):
        return np.array([
            self.screen_w, self.screen_h, 120., 120.,
            1., 1., 20., self.screen_w, self.screen_h
        ])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array([100., 50., 0., 60., 0., 1., 0., 0., 0.], np.float32) / self._normalizer()
        self.target_vx *= random.choice([1, -1])
        self.last_action = 0
        self.step_count = 0
        return self.state, {}

    def step(self, action):
        self.step_count += 1
        x, y, vx, vy, sin_theta, cos_theta, omega, dx, dy = self.state * self._normalizer()
        Fx = Fy = torque = 0.0
        theta = np.arctan2(sin_theta, cos_theta)

        # --- Thruster control ---
        if action == 1:  # main
            Fx = self.F_main * np.sin(theta)
            Fy = self.F_main * np.cos(theta)
        elif action in (2, 3):  # side
            s = 1 if action == 2 else -1
            torque = s * self.F_side * (self.h / 2)
            Fx += -s * self.F_side * np.cos(theta)
            Fy += -s * self.F_side * np.sin(theta)

        # --- Damping ---
        Fx += -self.b_linear * vx
        Fy += -self.b_linear * vy
        torque += -self.b_angular * omega

        # --- Integrate physics ---
        vy += ((Fy / self.m) - self.g) * self.dt
        vx += (Fx / self.m) * self.dt
        y += vy * self.dt
        x += vx * self.dt
        omega += (torque / self.I) * self.dt
        theta += omega * self.dt
        sin_theta, cos_theta = np.sin(theta), np.cos(theta)

        # --- Clamp values ---
        vx, vy = np.clip([vx, vy], -120, 120)
        omega = np.clip(omega, -20, 20)

        # --- Move target ---
        tx, ty = self.target_pos
        tx += self.target_vx * self.dt
        if tx < self.target_min_x or tx > self.target_max_x:
            self.target_vx *= -1
            tx = np.clip(tx, self.target_min_x, self.target_max_x)
        self.target_pos[0] = tx
        dx, dy = x - tx, y - ty

        # --- Floor collision ---
        landed = False
        if y <= self.floor_y:
            y, vy = self.floor_y, 0.0
            landed = True

        # --- Reward & done ---
        terminated = False
        truncated = False
        reward = -0.1  # small negative step penalty
        done = False

        if landed:
            dist = np.sqrt(dx*2 + dy*2)          # fixed: correct Euclidean distance
            if dist <= self.target_w / 2:
                reward += 10.0  # bonus landing tepat
            else:
                reward -= 1.0  # gagal landing target
            done = True  # terminate episode saat landing
            terminated = True

        if x < 0 or x > self.screen_w or y > self.screen_h:
            reward -= 1.0
            done = True
            terminated = True

        if self.step_count >= self.max_steps:
            truncated = True
            done = True

        self.state = np.array([x, y, vx, vy, sin_theta, cos_theta, omega, dx, dy], np.float32) / self._normalizer()
        self.last_action = action

        return self.state, reward, terminated, truncated, {}

    def render(self):
        if self.screen is None:
            self._init_pygame()

        x, y, vx, vy, sin_theta, cos_theta, omega, dx, dy = self.state * self._normalizer()
        theta = np.arctan2(sin_theta, cos_theta)

        self.screen.fill((0, 0, 0))

        fy = self.screen_h - self.floor_y
        pygame.draw.line(self.screen, (200, 200, 200), (0, fy), (self.screen_w, fy), 2)

        tx, ty = self.target_pos
        tx, ty = tx - self.target_w / 2, (self.screen_h - ty) - self.target_h / 2
        self.screen.blit(self.target_img, (int(tx), int(ty)))

        y_flip = self.screen_h - y
        deg = -np.degrees(theta)
        rocket = pygame.transform.rotate(self.rocket_img, deg)
        rect = rocket.get_rect(center=(x, y_flip))
        self.screen.blit(rocket, rect.topleft)

        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        if self.screen:
            pygame.quit()