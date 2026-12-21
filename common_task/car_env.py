"""
car_env.py - custom Gymnasium environment: a 2D car driving around a closed track.

Observation (7 numbers):
    5 ray-sensor distances (0..1, divided by the sensor range),
    current speed (0..1, divided by the natural top speed),
    previous steering value (-1..1).
Action (2 numbers, continuous, both in [-1, 1]):
    steer     (+1 = full left, -1 = full right)
    throttle  (+1 = full gas, 0 = coast, -1 = full brake). No reverse.
Reward per step:
    + progress made along the track this step
    - small time penalty
    - 10 extra if the car crashes / leaves the road / stalls (episode ends)
Episode ends (terminated) on crash, leaving the road, or standing still for 2 s.
Episode is cut off (truncated) after 100 simulated seconds (1000 steps at dt = 0.1).

Rendering with Pygame only starts when render_mode is "human" or "rgb_array",
so training (render_mode=None) is fast and headless.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from track import Track

# ----------------------------------------------------------------- constants
DT = 0.1             # seconds of simulated time per step
ACCEL = 20.0          # units/s^2 at full throttle
BRAKE_DECEL = 15.0   # units/s^2 at full brake
DRAG = 0.67          # 1/s, linear drag -> natural top speed = ACCEL / DRAG
WHEELBASE = 2.5      # distance between the axles
MAX_STEER = 0.45     # radians (about 26 degrees) at full steering lock
MAX_SPEED_REF = ACCEL / DRAG   # about 12 units/s, used to normalise the speed

N_RAYS = 5
RAY_ANGLES = np.deg2rad([-60.0, -30.0, 0.0, 30.0, 60.0])  # relative to the heading
RAY_RANGE = 30.0     # maximum sensor distance

CAR_LENGTH = 3.6     # only used for drawing
CAR_WIDTH = 1.8
CAR_RADIUS = 0.9     # the car counts as "crashed" when its centre gets this close to a wall

MAX_SECONDS = 100.0            # episode time limit (simulated seconds)
STALL_SECONDS = 2.0            # standing still this long ends the episode
STALL_SPEED = 0.2              # below this speed the car counts as standing still
TIME_PENALTY_PER_SEC = 0.1     # = 0.01 per step at dt = 0.1
CRASH_PENALTY = 10.0

WIN_W, WIN_H = 1000, 700       # Pygame window size


def step_physics(x, y, heading, speed, steer, throttle, dt=DT):
    """Kinematic bicycle-style car model with drag. Returns the new (x, y, heading, speed)."""
    steer = float(np.clip(steer, -1.0, 1.0)) * MAX_STEER
    throttle = float(np.clip(throttle, -1.0, 1.0))

    force = throttle * ACCEL if throttle >= 0 else throttle * BRAKE_DECEL
    speed += (force - DRAG * speed) * dt
    speed = max(speed, 0.0)              # drag can't push the car backwards; no reverse

    heading += speed / WHEELBASE * np.tan(steer) * dt
    x += speed * np.cos(heading) * dt
    y += speed * np.sin(heading) * dt
    return x, y, heading, speed


class CarEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, dt=DT, max_steps=None,
                 stall_seconds=STALL_SECONDS, render_fps=None, track=None):
        super().__init__()
        assert render_mode in (None, "human", "rgb_array"), "render_mode must be None, 'human' or 'rgb_array'"
        self.render_mode = render_mode
        self.dt = float(dt)
        self.max_steps = int(max_steps) if max_steps else int(round(MAX_SECONDS / self.dt))
        self.stall_steps = None if stall_seconds is None else max(1, int(round(stall_seconds / self.dt)))
        self.time_penalty = TIME_PENALTY_PER_SEC * self.dt
        self.render_fps = int(render_fps) if render_fps else int(round(1.0 / self.dt))
        self.track = track if track is not None else Track()

        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32),
            high=np.ones(7, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # state (filled in by reset)
        self.x = self.y = self.heading = self.speed = 0.0
        self.prev_steer = 0.0
        self.idx = 0
        self.s = 0.0
        self.total_progress = 0.0
        self.steps = 0
        self.stall_count = 0
        self.episode_reward = 0.0
        self.banner = ""
        self._ray_dists = np.full(N_RAYS, RAY_RANGE)

        # rendering state (created lazily)
        self._pg = None
        self._screen = None

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)          # seeds self.np_random - the ONLY source of randomness
        t = self.track

        # random start along the track; the same seed always gives the same start
        start = int(self.np_random.integers(t.n))
        lateral = float(self.np_random.uniform(-1.0, 1.0))
        yaw = float(self.np_random.uniform(-0.15, 0.15))
        if options and "start_index" in options:
            start = int(options["start_index"]) % t.n

        self.x, self.y = t.center[start] + t.normal[start] * lateral
        self.heading = float(t.tangent_angle[start] + yaw)
        self.speed = 0.0
        self.prev_steer = 0.0
        self.steps = 0
        self.stall_count = 0
        self.total_progress = 0.0
        self.episode_reward = 0.0
        self.banner = ""
        self.idx, self.s, _ = t.locate((self.x, self.y))   # full search once at the start
        return self._get_obs(), self._get_info(False, False)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -1.0, 1.0)
        steer, throttle = float(action[0]), float(action[1])

        self.x, self.y, self.heading, self.speed = step_physics(
            self.x, self.y, self.heading, self.speed, steer, throttle, self.dt
        )
        self.steps += 1

        # progress along the track (handle wrapping around the start/finish line)
        t = self.track
        self.idx, s, dist = t.locate((self.x, self.y), self.idx)
        delta = s - self.s
        if delta > t.length / 2:
            delta -= t.length
        elif delta < -t.length / 2:
            delta += t.length
        self.s = s
        self.total_progress += delta

        off_road = dist > t.half_width - CAR_RADIUS

        self.stall_count = self.stall_count + 1 if self.speed < STALL_SPEED else 0
        stalled = self.stall_steps is not None and self.stall_count >= self.stall_steps

        reward = delta - self.time_penalty
        terminated = bool(off_road or stalled)
        if terminated:
            reward -= CRASH_PENALTY
        truncated = bool(self.steps >= self.max_steps)

        self.prev_steer = steer
        self.episode_reward += reward
        return self._get_obs(), float(reward), terminated, truncated, self._get_info(off_road, stalled)

    # ------------------------------------------------------------- observation
    def _get_obs(self):
        self._ray_dists = self.track.cast_rays(
            (self.x, self.y), self.heading + RAY_ANGLES, RAY_RANGE
        )
        speed_n = min(self.speed / MAX_SPEED_REF, 1.0)
        obs = np.concatenate([self._ray_dists / RAY_RANGE, [speed_n, self.prev_steer]])
        return obs.astype(np.float32)

    def _get_info(self, off_road, stalled):
        return {
            "progress": self.total_progress,                       # distance driven along the track
            "laps": int(max(self.total_progress, 0.0) // self.track.length),
            "speed": self.speed,
            "crashed": bool(off_road),
            "stalled": bool(stalled),
        }

    # --------------------------------------------------------------- rendering
    def render(self):
        if self.render_mode is None:
            return None
        if self._pg is None:
            self._init_render()
        pg = self._pg

        # let the window be closed with the X button
        if self.render_mode == "human":
            pg.event.pump()
            if pg.event.get(pg.QUIT):
                self.close()
                raise SystemExit

        self._draw_frame()

        if self.render_mode == "human":
            pg.display.flip()
            self._clock.tick(self.render_fps)
            return None
        return np.transpose(np.array(pg.surfarray.array3d(self._screen)), (1, 0, 2))

    def close(self):
        if self._pg is not None:
            self._pg.display.quit()
            self._pg.font.quit()
            self._pg = None
            self._screen = None

    # ---- rendering internals ----
    def _init_render(self):
        import pygame
        self._pg = pygame
        pygame.display.init()
        pygame.font.init()
        if self.render_mode == "human":
            self._screen = pygame.display.set_mode((WIN_W, WIN_H))
            pygame.display.set_caption("CarEnv - 2D car on a track")
        else:
            self._screen = pygame.Surface((WIN_W, WIN_H))
        self._clock = pygame.time.Clock()
        names = "consolas,menlo,dejavusansmono,couriernew,monospace"
        self._font = pygame.font.SysFont(names, 16)
        self._big = pygame.font.SysFont(names, 40, bold=True)

        # world -> pixel transform (fit the whole track in the window)
        xmin, xmax, ymin, ymax = self.track.bounds()
        margin = 50
        self._scale = min((WIN_W - 2 * margin) / (xmax - xmin), (WIN_H - 2 * margin) / (ymax - ymin))
        self._ox = (WIN_W - (xmax - xmin) * self._scale) / 2 - xmin * self._scale
        self._oy = (WIN_H - (ymax - ymin) * self._scale) / 2 - ymin * self._scale

        # draw the static track once and reuse it every frame
        self._bg = pygame.Surface((WIN_W, WIN_H))
        self._bg.fill((24, 28, 34))
        px = self._px
        pygame.draw.polygon(self._bg, (62, 66, 74), [px(p) for p in self.track.outer_wall])
        pygame.draw.polygon(self._bg, (24, 28, 34), [px(p) for p in self.track.inner_wall])
        for wall in (self.track.outer_wall, self.track.inner_wall):
            pygame.draw.lines(self._bg, (235, 235, 235), True, [px(p) for p in wall], 2)
        for p in self.track.center[::6]:
            pygame.draw.circle(self._bg, (120, 124, 132), px(p), 2)
        # start / finish line
        a = self.track.center[0] + self.track.normal[0] * self.track.half_width
        b = self.track.center[0] - self.track.normal[0] * self.track.half_width
        pygame.draw.line(self._bg, (255, 215, 0), px(a), px(b), 3)

    def _px(self, p):
        return (int(self._ox + p[0] * self._scale), int(WIN_H - (self._oy + p[1] * self._scale)))

    def _draw_frame(self):
        pg, scr, px = self._pg, self._screen, self._px
        scr.blit(self._bg, (0, 0))

        # rays: green when far, red when close to a wall
        origin = (self.x, self.y)
        for ang, dist in zip(self.heading + RAY_ANGLES, self._ray_dists):
            end = (self.x + dist * np.cos(ang), self.y + dist * np.sin(ang))
            frac = dist / RAY_RANGE
            colour = (int(255 * (1 - frac)), int(220 * frac + 35), 60)
            pg.draw.line(scr, colour, px(origin), px(end), 2)
            pg.draw.circle(scr, colour, px(end), 4)

        # car: a rotated rectangle with a yellow front edge
        c, s = np.cos(self.heading), np.sin(self.heading)
        hl, hw = CAR_LENGTH / 2, CAR_WIDTH / 2
        local = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
        corners = [px((self.x + lx * c - ly * s, self.y + lx * s + ly * c)) for lx, ly in local]
        pg.draw.polygon(scr, (70, 150, 255), corners)
        pg.draw.line(scr, (255, 220, 40), corners[0], corners[1], 4)
        pg.draw.polygon(scr, (255, 255, 255), corners, 1)

        # HUD
        lines = [
            f"speed    {self.speed:5.1f} / {MAX_SPEED_REF:.0f}",
            f"time     {self.steps * self.dt:5.1f} s / {self.max_steps * self.dt:.0f} s",
            f"progress {self.total_progress:6.1f}  (lap = {self.track.length:.0f})",
            f"laps     {int(max(self.total_progress, 0) // self.track.length)}",
            f"reward   {self.episode_reward:6.1f}",
        ]
        for i, text in enumerate(lines):
            scr.blit(self._font.render(text, True, (230, 230, 230)), (14, 12 + 20 * i))
        if self.banner:
            img = self._big.render(self.banner, True, (255, 230, 90))
            scr.blit(img, img.get_rect(center=(WIN_W // 2, WIN_H // 2)))
