"""
game.py - 3D car game (Role 2): Ursina scene + networking.

    python game.py                              # single player
    python game.py --host 127.0.0.1             # join the server (start it first: python server.py)
    python game.py --host 192.168.1.20 --port 5555

Controls:  W/UP gas   S/DOWN brake/reverse   A/D or LEFT/RIGHT steer   R restart   ESC quit

Goal: survive until the timer runs out. Hitting trees, buildings or barricades costs health.
Yellow pads give a speed boost. Both players see the SAME scene because it is built from a seed
(--seed, default 1), so keep the seed equal on every computer.

Your own models (export from Blender as .glb, put the files in the same folder as game.py):
    Car.glb    your car   (any size: it is scaled automatically to CAR_LENGTH)
    Tree.glb   your tree  (any size: it is scaled automatically to TREE_HEIGHT)
If a file is missing, the game uses a simple built-in model instead.
"""
import argparse
import math
import os
import time

from ursina import *                                   # noqa: F401,F403  (Ursina's usual import)
from ursina.lights import AmbientLight, DirectionalLight
from ursina.prefabs.health_bar import HealthBar
from ursina.shaders import basic_lighting_shader

import random as pyrandom
from net_client import NetClient
from glb_model import load_glb

HERE = os.path.dirname(os.path.abspath(__file__))

# =============================================================== settings you can change
CAR_MODEL = "Car.glb"        # your Blender car (None = always use the built-in car)
TREE_MODEL = "Tree.glb"      # your Blender tree (None = always use the built-in tree)
CAR_MODEL_ROTATION_Y = 156.2 # turns this Car.glb to face forward (set 0 if you straighten it in Blender)
CAR_LENGTH = 4.0             # every car is scaled to this length, whatever the model's size
TREE_HEIGHT = 6.5            # every tree is scaled to this height (then varied randomly)
USE_LIGHTING = True          # set False if the shading looks wrong on your computer

# --- scene size (keep these the same on every computer)
ARENA = 160.0                # width/depth of the playing area
NUM_TREES = 45
NUM_BUILDINGS = 11
BLENDER_TREE_CHANCE = 0.5    # 0.0 = only built-in trees, 1.0 = only your Blender tree
NUM_BOOSTERS = 6
BARRICADE_LEN = 6.0

GAME_TIME = 90.0             # seconds
MAX_HEALTH = 100
MAX_SPEED = 30.0             # units per second
ACCEL = 22.0
BRAKE = 40.0
REVERSE_ACCEL = 12.0
MAX_REVERSE = 10.0
DRAG = 0.35
TURN_RATE = 120.0            # degrees per second at full steering
BOOST_TIME = 3.0
BOOST_RESPAWN = 8.0

# --- camera
CAM_FOLLOW = 4.0             # how quickly the camera swings behind the car (lower = calmer)
CAM_LEAN = 3.0               # lean in degrees while steering (0 = none, negative = other way)
CAM_SMOOTH = 5.0             # how quickly the lean and the zoom ease back

HALF = ARENA / 2
SHADER = basic_lighting_shader if USE_LIGHTING else None


# =============================================================== model helpers
def asset_exists(name):
    return bool(name) and os.path.exists(os.path.join(HERE, name))


def solid(**kw):
    """An Entity for the game world (gets lighting if enabled)."""
    return Entity(shader=SHADER, **kw)


def load_visual(parent, model_name, rot_y, axis, target, tint=None):
    """
    Load a Blender .glb as a child of `parent`, keeping its material colours (see glb_model.py).
    `tint` replaces the colour of the car body only, to tell other players apart.
    Returns (visual, (width, height, length)) or None if the model could not be used.
    """
    try:
        parts, dims = load_glb(os.path.join(HERE, model_name), rot_y, axis, target)
    except Exception as e:                                  # broken or unsupported file
        print(f"Could not load {model_name}: {e} - using the built-in model")
        return None
    visual = Entity(parent=parent)
    for p in parts:
        mesh = Mesh(vertices=[Vec3(*v) for v in p["vertices"]], normals=[Vec3(*n) for n in p["normals"]],
                    triangles=p["triangles"], mode="triangle")
        solid(parent=visual, model=mesh, double_sided=True,
              color=tint if tint is not None and p["body"] else Color(*p["color"]))
    return visual, dims


def build_default_car(parent, body_color):
    """A simple low-poly car made of boxes. Returns (width, height, length)."""
    solid(parent=parent, model="cube", color=body_color, scale=(1.9, 0.7, 4.0), y=0.75)           # body
    solid(parent=parent, model="cube", color=color.white, scale=(1.6, 0.55, 2.0), y=1.35, z=-0.3)  # cabin
    for x in (-0.95, 0.95):
        for z in (-1.3, 1.3):
            solid(parent=parent, model="cube", color=color.black, scale=(0.3, 0.7, 0.7), x=x, y=0.35, z=z)
    for x in (-0.6, 0.6):                                                                          # headlights
        solid(parent=parent, model="cube", color=color.yellow, scale=(0.4, 0.25, 0.1), x=x, y=0.85, z=2.0)
    return 2.0, 1.6, 4.0


def make_car(tint=None):
    """Returns (root entity, (width, height, length)). The root's forward direction is +Z."""
    root = Entity()
    fitted = load_visual(root, CAR_MODEL, CAR_MODEL_ROTATION_Y, "z", CAR_LENGTH, tint) if asset_exists(CAR_MODEL) else None
    if fitted:
        return root, fitted[1]
    return root, build_default_car(root, tint or color.azure)


def make_tree(x, z, rng):
    root = Entity(position=(x, 0, z), rotation_y=rng.uniform(0, 360), scale=rng.uniform(0.8, 1.3))
    use_blender = rng.random() < BLENDER_TREE_CHANCE      # always draw, so every player gets the same scene
    fitted = None
    if use_blender and asset_exists(TREE_MODEL):
        fitted = load_visual(root, TREE_MODEL, 0, "y", TREE_HEIGHT)
    if not fitted:
        solid(parent=root, model="cube", color=color.brown, scale=(0.7, 2.4, 0.7), y=1.2)
        solid(parent=root, model="cube", color=color.hsv(125, .6, .45), scale=(3.4, 2.6, 3.4), y=3.7)
        solid(parent=root, model="cube", color=color.hsv(110, .6, .6), scale=(2.2, 1.8, 2.2), y=5.5)
    root.collider = BoxCollider(root, center=Vec3(0, TREE_HEIGHT / 2, 0), size=Vec3(1.2, TREE_HEIGHT, 1.2))
    return root


def make_building(x, z, w, d, rng):
    """Two stacked boxes in different colours. Returns the colour of the lower box."""
    h1, h2 = rng.uniform(6, 16), rng.uniform(3, 8)
    hue = rng.uniform(0, 360)
    low = color.hsv(hue, .55, .9)
    solid(model="cube", position=(x, h1 / 2, z), scale=(w, h1, d), color=low, collider="box")
    solid(model="cube", position=(x, h1 + h2 / 2, z), scale=(w * .7, h2, d * .7),
          color=color.hsv((hue + rng.uniform(40, 180)) % 360, .5, .85))
    return low


def make_barricade(x, z, rot_y, i):
    seg = Entity(position=(x, 0, z), rotation_y=rot_y)
    solid(parent=seg, model="cube", scale=(BARRICADE_LEN, 0.6, 0.35), y=0.9,
          color=color.red if i % 2 else color.white)                                   # striped top bar
    for lx in (-BARRICADE_LEN / 2 + 0.4, BARRICADE_LEN / 2 - 0.4):
        solid(parent=seg, model="cube", scale=(0.3, 1.2, 0.6), x=lx, y=0.6, color=color.dark_gray)   # legs
    seg.collider = BoxCollider(seg, center=Vec3(0, 0.6, 0), size=Vec3(BARRICADE_LEN, 1.2, 0.8))


def angle_lerp(a, b, t):
    """Move angle a towards angle b (degrees) by fraction t, taking the short way round."""
    return a + ((b - a + 180) % 360 - 180) * t


# =============================================================== the game
class Game(Entity):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.rng = pyrandom.Random(args.seed)
        self.net = None
        self.others = {}              # network id -> {"car", "target", "ry", "dot"}
        self.send_timer = 0.0
        self.ping_timer = 0.0
        self.net_status = "Offline (single player)"
        self.buildings = []           # (x, z, w, d, colour) for the minimap
        self.boosters = []

        self.build_world()
        self.build_ui()
        self.connect()
        self.reset()

    # ------------------------------------------------------------------ world
    def build_world(self):
        Sky()
        if USE_LIGHTING:
            DirectionalLight(shadows=False).look_at(Vec3(1, -1.5, 1))
            AmbientLight(color=color.hsv(0, 0, 0.55))
        size = ARENA + 60
        solid(model="plane", scale=size, texture="white_cube", texture_scale=(size / 6, size / 6),
              color=color.hsv(110, .35, .62))

        # your car
        self.car, (w, h, l) = make_car()
        self.car.collider = BoxCollider(self.car, center=Vec3(0, h / 2, 0), size=Vec3(w * .9, h, l * .9))
        # Camera distances come from the car's size, so any car model works:
        radius = 0.5 * math.hypot(w, l)                    # radius of a circle around the car
        self.cam_dist = radius * 2 + 4                     # how far behind the car
        self.cam_height = h + 2.5                          # how high above the ground
        self.look_height = h * 0.6                         # where the camera looks (on the car)
        self.min_cam_dist = radius + 1.5                   # never closer than this to the car's centre

        # barricades around the edge
        count = math.ceil(ARENA / BARRICADE_LEN)
        for i in range(count):
            t = -HALF + (i + 0.5) * BARRICADE_LEN
            make_barricade(t, HALF, 0, i)
            make_barricade(t, -HALF, 0, i)
            make_barricade(HALF, t, 90, i)
            make_barricade(-HALF, t, 90, i)

        # buildings, trees and boosters at random free spots (same seed = same scene)
        taken = [(0.0, 0.0, 14.0)]                         # keep the start area clear

        def free_spot(radius):
            for _ in range(300):
                x = self.rng.uniform(-HALF + 10, HALF - 10)
                z = self.rng.uniform(-HALF + 10, HALF - 10)
                if all(math.hypot(x - px, z - pz) > radius + pr + 2 for px, pz, pr in taken):
                    taken.append((x, z, radius))
                    return x, z
            return None

        for _ in range(NUM_BUILDINGS):
            w_, d_ = self.rng.uniform(7, 13), self.rng.uniform(7, 13)
            spot = free_spot(math.hypot(w_, d_) / 2)
            if spot:
                self.buildings.append((spot[0], spot[1], w_, d_, make_building(spot[0], spot[1], w_, d_, self.rng)))
        for _ in range(NUM_TREES):
            spot = free_spot(1.8)
            if spot:
                make_tree(spot[0], spot[1], self.rng)
        for _ in range(NUM_BOOSTERS):
            spot = free_spot(2.5)
            if spot:
                pad = solid(model="cube", position=(spot[0], 0.08, spot[1]), scale=(3.2, 0.15, 3.2), color=color.yellow)
                gem = solid(model="cube", position=(spot[0], 1.2, spot[1]), scale=0.8, color=color.orange)
                self.boosters.append({"x": spot[0], "z": spot[1], "pad": pad, "gem": gem, "timer": 0.0, "dot": None})

    # ------------------------------------------------------------------ interface
    def build_ui(self):
        window.title = "Car Game"
        window.exit_button.visible = False
        left, top = window.top_left
        self.health_bar = HealthBar(max_value=MAX_HEALTH, value=MAX_HEALTH, position=(left + .03, top - .03),
                                    scale=(.35, .03), bar_color=color.lime.tint(-.25))
        self.shown_health = MAX_HEALTH
        self.timer_text = Text("", origin=(0, 0), position=(0, top - .04), scale=2)
        self.speed_text = Text("", position=(left + .03, -.43), scale=1.5)
        self.boost_text = Text("", position=(left + .03, -.37), scale=1.5, color=color.yellow)
        self.net_text = Text("", position=(left + .03, -.47), scale=1)
        self.msg_text = Text("", origin=(0, 0), position=(0, .1), scale=3, color=color.yellow)

        # minimap (top right): buildings as coloured rectangles, boosters yellow, you green, others red
        right = window.top_right[0]
        self.map = Entity(parent=camera.ui, model="quad", scale=.3, position=(right - .18, top - .19),
                          color=color.black66)
        for x, z, w, d, c in self.buildings:
            Entity(parent=self.map, model="quad", position=self.map_pos(x, z, -.005), scale=(w / ARENA, d / ARENA), color=c)
        for b in self.boosters:
            b["dot"] = Entity(parent=self.map, model="quad", position=self.map_pos(b["x"], b["z"], -.01),
                              scale=.03, color=color.yellow)
        self.me_dot = Entity(parent=self.map, model="quad", scale=.045, color=color.lime, z=-.02)

    def map_pos(self, x, z, depth=-.02):
        return Vec3(x / ARENA, z / ARENA, depth)

    # ------------------------------------------------------------------ network
    def connect(self):
        if not self.args.host:
            return
        try:
            self.net = NetClient(self.args.host, self.args.port).connect()
            self.net_status = f"Online as player {self.net.my_id}"
        except ConnectionError as e:
            print(e, "- starting in single player mode")
            self.net_status = "Could not connect (single player)"

    def network(self, dt):
        if not self.net:
            return
        for msg in self.net.poll():
            kind = msg.get("type")
            if kind == "state":
                self.on_other_state(msg)
            elif kind == "left":
                self.remove_other(msg.get("id"))
            elif kind == "disconnected":                      # the server went away: keep playing alone
                for pid in list(self.others):
                    self.remove_other(pid)
                self.net = None
                self.net_status = "Disconnected from server (single player)"
                return
        self.send_timer -= dt
        if self.send_timer <= 0:
            self.send_timer = 1 / 20                          # 20 updates per second
            self.net.send_state(self.car.x, self.car.z, self.speed, self.car.rotation_y)
        self.ping_timer -= dt
        if self.ping_timer <= 0:
            self.ping_timer = 1.0
            self.net.ping()
        ping = f", ping {self.net.last_rtt_ms:.1f} ms" if self.net.last_rtt_ms is not None else ""
        self.net_status = f"Online as player {self.net.my_id}, {len(self.others) + 1} playing{ping}"

        # smooth the other cars between the 20 Hz updates
        k = min(1.0, 12 * dt)
        for o in self.others.values():
            o["car"].position = lerp(o["car"].position, o["target"], k)
            o["car"].rotation_y = angle_lerp(o["car"].rotation_y, o["ry"], k)
            o["dot"].position = self.map_pos(o["car"].x, o["car"].z)

    def on_other_state(self, msg):
        pid = msg.get("id")
        target = Vec3(msg["x"], 0, msg["z"])
        if pid not in self.others:
            car, _ = make_car(tint=color.red)
            car.position, car.rotation_y = target, msg.get("ry", 0)
            dot = Entity(parent=self.map, model="quad", scale=.045, color=color.red, z=-.02)
            self.others[pid] = {"car": car, "target": target, "ry": msg.get("ry", 0), "dot": dot}
        self.others[pid]["target"] = target
        self.others[pid]["ry"] = msg.get("ry", self.others[pid]["ry"])

    def remove_other(self, pid):
        o = self.others.pop(pid, None)
        if o:
            destroy(o["car"])
            destroy(o["dot"])

    # ------------------------------------------------------------------ game logic
    def reset(self):
        self.health = MAX_HEALTH
        self.time_left = GAME_TIME
        self.speed = 0.0
        self.boost_left = 0.0
        self.hit_cooldown = 0.0
        self.over = False
        self.turning = 0.0            # -1 (left) to 1 (right), used for the camera lean
        self.car.position = Vec3(0, 0, 0)
        self.car.rotation_y = 0
        for b in self.boosters:
            b["timer"] = 0.0
            b["pad"].enabled = b["gem"].enabled = b["dot"].enabled = True
        self.msg_text.text = ""
        self.update_camera(0, snap=True)

    def drive(self, dt):
        boosting = self.boost_left > 0
        max_speed = MAX_SPEED * (1.5 if boosting else 1.0)
        accel = ACCEL * (1.8 if boosting else 1.0)
        if self.over:
            throttle = steer = 0                              # the car just coasts to a stop
        else:
            throttle = held_keys["w"] + held_keys["up arrow"] - held_keys["s"] - held_keys["down arrow"]
            steer = held_keys["d"] + held_keys["right arrow"] - held_keys["a"] - held_keys["left arrow"]

        if throttle > 0:
            self.speed += accel * dt
        elif throttle < 0:
            self.speed -= (BRAKE if self.speed > 0 else REVERSE_ACCEL) * dt
        self.speed -= self.speed * DRAG * dt
        self.speed = max(-MAX_REVERSE, min(self.speed, max_speed))

        # you can only turn when moving, and steering flips when reversing
        grip = min(abs(self.speed) / 6.0, 1.0) * (1 if self.speed >= 0 else -1)
        self.turning = steer * grip
        old_pos, old_rot = self.car.position, self.car.rotation_y
        self.car.rotation_y += steer * TURN_RATE * grip * dt
        self.car.position += self.car.forward * self.speed * dt
        self.car.x = max(-HALF + 2, min(self.car.x, HALF - 2))   # safety net: stay inside the barricades
        self.car.z = max(-HALF + 2, min(self.car.z, HALF - 2))

        # collisions with trees, buildings and barricades
        if self.car.intersects().hit:
            self.car.position, self.car.rotation_y = old_pos, old_rot
            if self.hit_cooldown <= 0 and not self.over:
                self.health -= 6 + abs(self.speed) * 0.6
                self.hit_cooldown = 0.6
            self.speed = -self.speed * 0.3                    # bounce back a little
        self.hit_cooldown -= dt

    def check_boosters(self, dt):
        self.boost_left = max(0.0, self.boost_left - dt)
        for b in self.boosters:
            b["gem"].rotation_y += 120 * dt
            if b["timer"] > 0:                                # waiting to respawn
                b["timer"] -= dt
                if b["timer"] <= 0:
                    b["pad"].enabled = b["gem"].enabled = b["dot"].enabled = True
            elif math.hypot(self.car.x - b["x"], self.car.z - b["z"]) < 2.8:
                self.boost_left = BOOST_TIME
                b["timer"] = BOOST_RESPAWN
                b["pad"].enabled = b["gem"].enabled = b["dot"].enabled = False

    def update_camera(self, dt, snap=False):
        """Calm chase camera. Its angles are set directly, so the horizon can never drift."""
        ease = 1.0 if snap else 1 - math.exp(-CAM_SMOOTH * dt)
        if snap:
            self.cam_yaw, self.cam_roll, self.cam_zoom = self.car.rotation_y, 0.0, 1.0
        else:
            self.cam_yaw = angle_lerp(self.cam_yaw, self.car.rotation_y, 1 - math.exp(-CAM_FOLLOW * dt))
            self.cam_roll += (self.turning * CAM_LEAN - self.cam_roll) * ease

        pos = self.car.world_position
        target = pos + Vec3(0, self.look_height, 0)
        back = Vec3(-math.sin(math.radians(self.cam_yaw)), 0, -math.cos(math.radians(self.cam_yaw)))
        rise = self.cam_height - self.look_height
        arm = back * self.cam_dist + Vec3(0, rise, 0)          # from the car to the ideal camera spot
        dist = arm.length()

        # move closer if a tree or building is behind us: at once going in, gently coming back out
        hit = raycast(target, arm / dist, distance=dist, ignore=[self.car])
        room = max(hit.distance - 0.5, 0) / dist if hit.hit else 1.0
        self.cam_zoom = room if room < self.cam_zoom else self.cam_zoom + (room - self.cam_zoom) * ease

        flat = max(self.cam_dist * self.cam_zoom, self.min_cam_dist)      # never inside the car
        height = self.look_height + rise * self.cam_zoom
        camera.position = pos + back * flat + Vec3(0, height, 0)
        pitch = math.degrees(math.atan2(height - self.look_height, flat))
        camera.rotation = Vec3(pitch, self.cam_yaw, self.cam_roll)

    def update_ui(self):
        shown = max(1, int(self.health)) if self.health > 0 else 0
        if shown != self.shown_health:          # setting the value restarts the bar's animation
            self.health_bar.value = self.shown_health = shown
        self.timer_text.text = f"{max(0, self.time_left):4.1f} s"
        self.speed_text.text = f"{abs(self.speed) * 3.6:3.0f} km/h"
        self.boost_text.text = f"BOOST {self.boost_left:.1f}" if self.boost_left > 0 else ""
        self.net_text.text = self.net_status
        self.me_dot.position = self.map_pos(self.car.x, self.car.z)

    # ------------------------------------------------------------------ per-frame hooks
    def update(self):
        dt = time.dt
        if not self.over:
            self.time_left -= dt
            if self.health <= 0:
                self.over, self.msg_text.text = True, "GAME OVER\npress R to restart"
            elif self.time_left <= 0:
                self.over, self.msg_text.text = True, "TIME UP - YOU SURVIVED!\npress R to restart"
        self.drive(dt)
        self.check_boosters(dt)
        self.network(dt)
        self.update_camera(dt)
        self.update_ui()

    def input(self, key):
        if key == "r":
            self.reset()
        elif key == "escape":
            application.quit()


def create(args):
    """Create the window and the game. (Separate from main() so it can be tested.)"""
    app = Ursina(title="Car Game", borderless=False, editor_ui_enabled=False)
    window.fps_counter.enabled = True
    game = Game(args)
    camera.fov = 85
    return app, game


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="3D car game")
    p.add_argument("--host", default=None, help="server address to join (leave out for single player)")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--seed", type=int, default=1, help="scene seed (keep it the same for all players)")
    return p.parse_args(argv)


def main():
    app, game = create(parse_args())
    app.run()


if __name__ == "__main__":
    main()
