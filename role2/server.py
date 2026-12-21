"""
server.py - TCP game server for the 3D car game (Role 2).

Protocol: one JSON object per line ("newline-delimited JSON") over TCP.

  client -> server
    {"type": "state", "x": 1.0, "z": 2.0, "speed": 5.0, "ry": 90.0}   my position, speed, heading
    {"type": "ping",  "t": 123.456}                                    for round-trip-time (RTT) tests

  server -> client
    {"type": "welcome", "id": 1, "players": [2, 3]}                    your id + who is already here
    {"type": "join",  "id": 2}                                         someone connected
    {"type": "state", "id": 2, "x": .., "z": .., "speed": .., "ry": ..}  someone else's state
    {"type": "left",  "id": 2}                                         someone disconnected
    {"type": "pong",  "t": 123.456}                                    reply to your ping (same t)

Threading: every client gets a reader thread (receives + broadcasts) and a writer
thread (sends from a queue), so one slow or dead client can never block the others.
A client that disconnects (politely or not) is removed and the server carries on.

    python server.py                 # listen on 0.0.0.0:5555
    python server.py --port 6000
"""
import argparse
import json
import queue
import socket
import threading
import time

ALLOWED_KEYS = ("x", "z", "speed", "ry")   # fields a client may put in a state message


def encode(msg):
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


class ClientConn:
    """Server-side record of one connected client."""

    def __init__(self, cid, conn, addr):
        self.id = cid
        self.conn = conn
        self.addr = addr
        self.out_q = queue.Queue(maxsize=256)   # messages waiting to be sent to this client
        self.closed = False

    def send(self, msg):
        """Queue a message for this client (never blocks)."""
        try:
            self.out_q.put_nowait(encode(msg))
        except queue.Full:
            pass    # client is far behind; drop (newer positions replace old ones anyway)


class GameServer:
    def __init__(self, host="0.0.0.0", port=5555, verbose=True):
        self.host = host
        self.port = port
        self.verbose = verbose
        self.clients = {}                 # id -> ClientConn
        self.lock = threading.Lock()      # protects self.clients and _next_id
        self._next_id = 1
        self._sock = None
        self._running = False

    def log(self, *args):
        if self.verbose:
            print(time.strftime("%H:%M:%S"), *args, flush=True)

    # ------------------------------------------------------------ start / stop
    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]      # useful when port=0 (pick any free port)
        self._running = True
        threading.Thread(target=self._accept_loop, daemon=True).start()
        self.log(f"server listening on {self.host}:{self.port}")
        return self

    def stop(self):
        self._running = False
        try:                                          # wake up the blocked accept()
            socket.create_connection(("127.0.0.1", self.port), timeout=0.5).close()
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        with self.lock:
            clients = list(self.clients.values())
        for c in clients:
            self._close(c)

    # ------------------------------------------------------------ threads
    def _accept_loop(self):
        while self._running:
            try:
                conn, addr = self._sock.accept()
            except OSError:
                break
            if not self._running:
                conn.close()
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # low latency: no Nagle delay
            with self.lock:
                cid = self._next_id
                self._next_id += 1
            client = ClientConn(cid, conn, addr)
            threading.Thread(target=self._writer, args=(client,), daemon=True).start()
            threading.Thread(target=self._reader, args=(client,), daemon=True).start()

    def _writer(self, client):
        """Sends queued messages to one client."""
        try:
            while not client.closed:
                try:
                    data = client.out_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                client.conn.sendall(data)
        except OSError:
            pass
        finally:
            self._close(client)

    def _reader(self, client):
        """Receives messages from one client and reacts to them."""
        with self.lock:
            others = list(self.clients)
            self.clients[client.id] = client
        client.send({"type": "welcome", "id": client.id, "players": others})
        self._broadcast({"type": "join", "id": client.id}, exclude=client.id)
        self.log(f"client {client.id} connected from {client.addr[0]}:{client.addr[1]} "
                 f"({len(others) + 1} online)")
        try:
            with client.conn.makefile("r", encoding="utf-8", errors="replace") as f:
                while True:
                    line = f.readline(65536)         # cap the line length
                    if not line:                     # empty string = the client closed the connection
                        break
                    self._handle_line(client, line)
        except OSError:                              # e.g. connection reset by peer
            pass
        finally:
            self._drop(client)

    # ------------------------------------------------------------ message handling
    def _handle_line(self, client, line):
        try:
            msg = json.loads(line)
        except ValueError:
            return                                   # ignore garbage instead of crashing
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        if kind == "ping":
            client.send({"type": "pong", "t": msg.get("t")})
        elif kind == "state":
            out = {k: msg[k] for k in ALLOWED_KEYS
                   if isinstance(msg.get(k), (int, float)) and not isinstance(msg.get(k), bool)}
            if "x" in out and "z" in out:
                out.update(type="state", id=client.id)
                self._broadcast(out, exclude=client.id)

    def _broadcast(self, msg, exclude=None):
        with self.lock:
            targets = [c for cid, c in self.clients.items() if cid != exclude]
        for c in targets:
            c.send(msg)

    def _close(self, client):
        client.closed = True
        try:
            client.conn.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            client.conn.close()
        except OSError:
            pass

    def _drop(self, client):
        """Remove a client (clean or abrupt disconnect) and tell the others."""
        with self.lock:
            existed = self.clients.pop(client.id, None) is not None
            remaining = len(self.clients)
        self._close(client)
        if existed:
            self._broadcast({"type": "left", "id": client.id})
            self.log(f"client {client.id} disconnected ({remaining} online)")


def main():
    parser = argparse.ArgumentParser(description="Car game TCP server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()
    server = GameServer(args.host, args.port).start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nshutting down")
        server.stop()


if __name__ == "__main__":
    main()
