# NeuroDrive — Role 2: 3D Game Development & Networking

A 3D multiplayer-style car game built with **Python, Ursina and TCP sockets** for Role 2 of the Car RL / Gymnasium assignment. The game includes a drivable car, a third-person chase camera, a generated arena, obstacles, health and timer systems, a minimap, and speed boosters. A TCP server relays player state between two or more game clients.

> **Current testing note:** The game and two-client communication have been tested using two game instances on the same computer. RTT measurements below are **localhost measurements**, not measurements over Wi-Fi or a LAN.

## Assignment requirements covered

| Role 2 requirement | Implementation |
|---|---|
| 3D scene and drivable car in Ursina | `game.py` builds the arena and handles keyboard-driven car movement. |
| Third-person chase camera | Smooth follow camera with a small steering lean and camera obstruction handling. |
| Obstacles and collisions | Trees, buildings and edge barricades use colliders; impacts reduce health. |
| Health bar and timer | On-screen health bar, health value, countdown timer and end-of-game message. |
| TCP socket server and two clients | `server.py` accepts clients; `net_client.py` connects each game instance. |
| Exchange positions and speeds as JSON | Clients send `x`, `z`, `speed` and `ry` fields in JSON state messages. |
| Threads and queues | Socket reading and writing run in background threads; queues separate networking from the Ursina game loop. |
| Handle disconnects | The server removes disconnected clients and informs the remaining clients. The game falls back to single-player mode if its server connection is lost. |
| Measure round-trip time (RTT) | `rtt_test.py` measures ping/pong RTT and saves statistics to `results/rtt_results.txt`. |
| Bonus feature | Both a minimap and speed boosters are implemented. |

## Features

- **Drivable car:** W / Up Arrow accelerates, S / Down Arrow brakes and reverses, and A / D or the arrow keys steer.
- **Generated arena:** A bounded arena with barricades, trees and low-poly buildings. The scene is generated from a seed so clients using the same seed create the same layout.
- **Blender assets:** `Car.glb` and `Tree.glb` are loaded when present. Built-in models are used as fallbacks if either asset is missing.
- **Mixed trees:** The scene can randomly use the Blender tree or the built-in tree model.
- **Collision and health:** Hitting trees, buildings or barricades reduces health, with a short hit cooldown and a small bounce-back effect.
- **Timer:** The objective is to survive until the countdown ends.
- **Speed boosters:** Yellow pads temporarily increase acceleration and maximum speed, then respawn after a cooldown.
- **Minimap:** Shows the arena layout, buildings, boosters, the local player and connected players.
- **Multiplayer state display:** Other connected players' cars are shown and their positions and headings are smoothly interpolated between network updates.

## Project structure

Place the files in one folder. The two Blender assets should sit beside the Python scripts.

```text
role2/
├── game.py             # Ursina game, controls, UI, world and game/network integration
├── glb_model.py        # Custom GLB mesh/material-colour loader
├── server.py           # TCP server; relays player states and handles disconnects
├── net_client.py       # TCP client used by the game and RTT test
├── test_network.py     # Automated networking checks
├── rtt_test.py         # RTT measurement utility
├── Car.glb             # Custom Blender car model (optional; fallback is available)
├── Tree.glb            # Custom Blender tree model (optional; fallback is available)
└── results/            # Created automatically by RTT tests
    └── rtt_results.txt
```

The updated `game.py` and `glb_model.py` must be used together. `game.py` imports `load_glb` from `glb_model.py`. The server, client and test scripts are separate files and must also be present in the same project folder.

## Requirements

Tested development environment:

- **Python:** 3.12.10
- **Ursina:** 8.3.0
- **Operating system used for testing:** Windows

The game uses Ursina for rendering and input. The networking, JSON handling, queues, threading, timing, and GLB parsing code use Python's standard library.

Install Ursina from PowerShell or Command Prompt:

```bash
python -m pip install ursina==8.3.0
```

Check the installation:

```bash
python --version
python -m pip show ursina
```

## Running the game

### Single-player mode

From the project folder:

```bash
python game.py
```

### Multiplayer mode on one computer

Open separate terminals in the project folder.

**Terminal 1 — start the server:**

```bash
python server.py
```

By default, the server listens on `0.0.0.0:5555`.

**Terminal 2 — start Player 1:**

```bash
python game.py --host 127.0.0.1 --port 5555
```

**Terminal 3 — start Player 2:**

```bash
python game.py --host 127.0.0.1 --port 5555
```

Each client receives a player ID. The game displays the connection status and the latest ping, and each player should see the other player's car. The default scene seed is `1`; use the same seed on all clients so that the generated arena matches.

Optional arguments:

```bash
python game.py --host 127.0.0.1 --port 5555 --seed 1
python server.py --port 6000
```

When using a non-default server port, pass the same port to the game clients with `--port`.

## Controls

| Key | Action |
|---|---|
| `W` / `Up Arrow` | Accelerate |
| `S` / `Down Arrow` | Brake / reverse |
| `A` / `Left Arrow` | Steer left |
| `D` / `Right Arrow` | Steer right |
| `R` | Restart the round |
| `Esc` | Quit |

## Configurable game settings

The main constants are grouped near the top of `game.py`. They can be adjusted without changing the game logic.

| Setting | Purpose |
|---|---|
| `CAR_MODEL`, `TREE_MODEL` | Blender asset filenames; set to `None` to use built-in models. |
| `CAR_MODEL_ROTATION_Y` | Corrects the custom car model's forward orientation. |
| `CAR_LENGTH`, `TREE_HEIGHT` | Target dimensions used when fitting the imported models. |
| `USE_LIGHTING` | Enables or disables the lighting shader used for game-world objects. |
| `ARENA` | Width and depth of the square arena. |
| `NUM_TREES`, `NUM_BUILDINGS` | Number of trees and buildings generated in the scene. |
| `BLENDER_TREE_CHANCE` | Probability of choosing the Blender tree instead of the built-in tree (`0.0` to `1.0`). |
| `NUM_BOOSTERS` | Number of speed booster pads. |
| `GAME_TIME`, `MAX_HEALTH` | Round duration and starting health. |
| `MAX_SPEED`, `ACCEL`, `BRAKE`, `TURN_RATE` | Main driving parameters. |
| `CAM_FOLLOW`, `CAM_LEAN`, `CAM_SMOOTH` | Chase-camera follow and steering-lean behaviour. |

Keep the scene-generation settings and `--seed` the same on all clients for a matching arena.

## Networking design

### Message format

The application uses **newline-delimited JSON** over TCP: each JSON object is encoded as one line ending in `\n`.

A client sends a player-state message containing:

```json
{"type":"state","x":1.0,"z":2.0,"speed":5.0,"ry":90.0}
```

The fields represent the player's X/Z position, speed and Y-axis heading. The game sends state updates at approximately **20 updates per second**.

Other message types include:

| Direction | Type | Purpose |
|---|---|---|
| Server → client | `welcome` | Assigns a client ID and reports players already connected. |
| Server → other clients | `join` | Announces a newly connected player. |
| Client → server | `state` | Sends the client's position, speed and heading. |
| Server → other clients | `state` | Relays a player's state, including the sender's ID. |
| Client → server | `ping` | Requests an RTT measurement. |
| Server → client | `pong` | Replies to a ping with its timestamp. |
| Server → remaining clients | `left` | Announces that a player disconnected. |

The server does not send a client's state back to that same client.

### Threads and queues

Networking is kept out of the real-time Ursina update loop:

- Each game client has a background **reader thread** for incoming server messages and a background **writer thread** for outgoing messages.
- The client uses an incoming queue for messages received from the server and an outgoing queue for messages waiting to be sent.
- The game loop calls `send_state()` to queue data and `poll()` to retrieve received messages. These game-facing operations do not wait for socket reads or writes.
- On the server, each connected client has a reader thread and a writer thread. Outgoing messages are placed in that client's send queue.
- Bounded queues prevent unlimited message buildup. When a client queue is full, older state data can be dropped so that the system favours more recent player positions.

The server also enables `TCP_NODELAY` on accepted sockets to avoid Nagle buffering delays for small, frequent game messages.

### Disconnect handling

If a client closes its connection or its socket fails, the server removes that client and broadcasts a `left` message. If the server connection disappears, the client reports a `disconnected` event. The game removes remote-player objects and continues in single-player mode instead of terminating the game.

## Testing

### 1. Automated networking checks

Run:

```bash
python test_network.py
```

The test script checks that:

- Two clients can connect and receive different IDs.
- Player position and speed data are relayed to the other client, without echoing the state to its sender.
- Ping/pong RTT measurement works.
- Malformed JSON messages are ignored without crashing the server.
- An abrupt client disconnect is detected and broadcast.
- A normal client disconnect is handled correctly.
- New clients can connect after another client leaves.
- Clients are notified if the server shuts down.

The networking checks passed in the local test run.

### 2. RTT measurement

The RTT utility can start a temporary local server itself, so a separate server terminal is not required for these two commands.

**Without background traffic:**

```bash
python rtt_test.py --local --count 500
```

**With simulated background traffic:**

```bash
python rtt_test.py --local --load --count 500
```

The load mode starts a second client that sends state messages at 60 Hz while the test client measures RTT. Results are printed in the terminal and appended to `results/rtt_results.txt`.

#### Measured results

The following values were recorded during the local test run:

| Metric | Without background traffic | With background traffic |
|---|---:|---:|
| Pings sent | 500 | 500 |
| Packet loss | 0 / 500 (0%) | 0 / 500 (0%) |
| Minimum RTT | 0.118 ms | 0.092 ms |
| Average RTT | **0.267 ms** | **0.274 ms** |
| Median RTT | 0.252 ms | 0.261 ms |
| 95th-percentile RTT | 0.375 ms | 0.400 ms |
| Maximum RTT | 0.790 ms | 0.609 ms |
| Standard deviation | 0.069 ms | 0.072 ms |

The measured average RTT increased by 0.007 ms in the background-traffic test. Both tests recorded zero lost pings. These measurements describe communication over the loopback interface (`127.0.0.1`) on one computer; they should not be presented as Wi-Fi, LAN or Internet latency results.

## Challenges faced and fixes

| Challenge | Fix / resolution |
|---|---|
| The chase-camera view rolled or rotated too much while steering and did not settle cleanly. | Reworked the camera update to calculate its yaw and roll directly, use smoothed heading follow, apply only a small steering lean, and ease the lean back towards level when steering stops. Camera distance is also adjusted when an obstacle blocks the view. |
| Blender model colours were not appearing correctly in the game. | Added `glb_model.py` to read GLB mesh geometry and flat PBR base-colour values, apply model transforms and scale the result for Ursina. Built-in models remain as fallbacks. The current custom loader handles flat material colours; it explicitly does not handle embedded image textures. |
| Exported Blender assets included unwanted flat geometry. | The unwanted sheet/plane geometry was identified as part of the exported model and removed from the Blender asset. |
| The health bar appeared not to move, and the health label showed unnecessary decimal places. | The game now updates the health bar only when the displayed integer health value changes, rather than restarting its animation every frame. Health is displayed as a whole number. |
| The environment contained more trees and buildings than desired. | Reduced the default scene counts to 45 trees and 11 buildings, with both values configurable near the top of `game.py`. |
| The scene needed a mixture of custom and built-in trees while remaining consistent for both players. | Added `BLENDER_TREE_CHANCE` and used the seeded random generator to select tree types, keeping the generated scene consistent when clients use the same seed and settings. |
| Socket reads/writes could stall a real-time game loop, and a client could disconnect unexpectedly. | Moved socket work to background reader/writer threads, used queues between networking and the game loop, and added server-side client cleanup and disconnect notifications. |
| RTT needed to be measured without another computer. | Added a local test mode that starts a temporary server, plus a background-load mode to measure ping/pong RTT while another client sends state updates. |

## Current scope and limitations

- Multiplayer was tested with **two game instances on the same computer**, connecting through `127.0.0.1`. A two-computer LAN test was not performed.
- RTT results are therefore localhost results and do not represent network latency between separate devices.
- The multiplayer state message contains position, speed and heading. Remote cars are visually moved using received position and heading updates; the game does not implement authoritative server-side physics simulation.
- The custom GLB loader reads mesh geometry and flat material base colours. It does not load image-based GLB textures; the supplied assets should use supported flat material colours unless the loader is extended.
- The generated arena must use the same seed and scene settings on each client for matching obstacle and booster placement.


## Demo

🎥 **Project Demonstration:**  
[Watch the demo video on Google Drive](https://drive.google.com/file/d/1yljKhchyX_yPyPRw7D64G-5V6Ob-e37u/view?usp=sharing)

## Screenshot of server working

![NeuroDrive Sever Working Screenshot](NeuroDriveServer.png)


## Assignment deliverables / demonstration checklist

- [ ] Show the 3D arena and drivable car.
- [ ] Show obstacle collisions and health reduction.
- [ ] Show the timer and end-of-round behaviour.
- [ ] Show a speed booster being collected.
- [ ] Show the minimap with the local player and another connected player.
- [ ] Run two game instances and demonstrate player-state exchange.
- [ ] Run `python test_network.py` and retain the successful output.
- [ ] Retain `results/rtt_results.txt` and include the localhost measurement caveat in the report.
- [ ] Include screenshots of the game and terminal test results in the final submission.

---



**Role:** 2 — 3D Game Development & Networking  
**Engine:** Ursina  
**Language:** Python  
**Networking:** TCP sockets with newline-delimited JSON
