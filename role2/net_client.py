"""
net_client.py - network client for the game loop (Role 2).

The game loop must never wait for the network, so all socket work happens in two
background threads and the game only touches two queues:

    game loop  --send_state()-->  [outgoing queue] --> writer thread --> socket
    game loop  <--poll()--------  [incoming queue] <-- reader thread <-- socket

Usage inside a game:
    net = NetClient("127.0.0.1", 5555).connect()
    ...every frame...
    net.send_state(x, z, speed, ry)          # returns immediately
    for msg in net.poll():                    # returns immediately (maybe an empty list)
        ...handle msg["type"] in ("state", "join", "left", "disconnected")
"""
import json
import queue
import socket
import threading
import time


def _put_drop_oldest(q, item):
    """Put `item` on a bounded queue; if it is full, throw the oldest item away."""
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class NetClient:
    def __init__(self, host="127.0.0.1", port=5555, connect_timeout=3.0):
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.incoming = queue.Queue(maxsize=1000)   # server -> game
        self.outgoing = queue.Queue(maxsize=200)    # game -> server
        self.my_id = None
        self.connected = False
        self.last_rtt_ms = None
        self._sock = None
        self._welcome = threading.Event()
        self._pong = threading.Event()
        self._closed_by_user = False
        self._disc_sent = False

    # ------------------------------------------------------------ connection
    def connect(self):
        """Connect and start the background threads. Raises ConnectionError on failure."""
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        except OSError as e:
            raise ConnectionError(f"could not connect to {self.host}:{self.port} ({e})") from e
        self._sock.settimeout(None)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connected = True
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._writer, daemon=True).start()
        if not self._welcome.wait(self.connect_timeout):
            self.close()
            raise ConnectionError("server did not send a welcome message")
        return self

    def close(self):
        self._closed_by_user = True
        self.connected = False
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass

    # ------------------------------------------------------------ game-facing API (never blocks)
    def send_state(self, x, z, speed, ry=0.0):
        if self.connected:
            _put_drop_oldest(self.outgoing, {"type": "state", "x": round(x, 3), "z": round(z, 3),
                                             "speed": round(speed, 3), "ry": round(ry, 2)})

    def poll(self):
        """Return every message that has arrived since the last call (possibly an empty list)."""
        msgs = []
        while True:
            try:
                msgs.append(self.incoming.get_nowait())
            except queue.Empty:
                return msgs

    def ping(self):
        """Fire-and-forget ping; the answer updates self.last_rtt_ms."""
        if self.connected:
            _put_drop_oldest(self.outgoing, {"type": "ping", "t": time.perf_counter()})

    def ping_blocking(self, timeout=1.0):
        """Send one ping and wait for its pong. Returns the RTT in ms, or None on timeout.
        (For measurement scripts only - do not call this from the game loop.)"""
        self._pong.clear()
        self.ping()
        if self._pong.wait(timeout):
            return self.last_rtt_ms
        return None

    # ------------------------------------------------------------ background threads
    def _reader(self):
        try:
            with self._sock.makefile("r", encoding="utf-8", errors="replace") as f:
                while True:
                    line = f.readline(65536)
                    if not line:
                        break
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(msg, dict):
                        continue
                    kind = msg.get("type")
                    if kind == "pong":
                        if isinstance(msg.get("t"), (int, float)):
                            self.last_rtt_ms = (time.perf_counter() - msg["t"]) * 1000.0
                        self._pong.set()
                    else:
                        if kind == "welcome":
                            self.my_id = msg.get("id")
                            self._welcome.set()
                        _put_drop_oldest(self.incoming, msg)
        except (OSError, ValueError):
            pass
        finally:
            self.connected = False
            if not self._closed_by_user and not self._disc_sent:
                self._disc_sent = True
                _put_drop_oldest(self.incoming, {"type": "disconnected"})

    def _writer(self):
        try:
            while self.connected:
                try:
                    msg = self.outgoing.get(timeout=0.2)
                except queue.Empty:
                    continue
                data = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
                self._sock.sendall(data)
        except OSError:
            self.connected = False
            try:
                self._sock.shutdown(socket.SHUT_RDWR)    # wakes up the reader thread too
            except OSError:
                pass
