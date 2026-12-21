"""
test_network.py - automated checks of the server and client.  Run:  python test_network.py

Checks: two clients exchange JSON state, ping/pong works, garbage input is ignored,
an abruptly killed client does not crash the server, and new clients can still join.
"""
import json
import socket
import struct
import time

from net_client import NetClient
from server import GameServer


def wait_for(client, kind, timeout=2.0, **match):
    """Poll `client` until a message of this type (with matching fields) arrives."""
    end = time.time() + timeout
    while time.time() < end:
        for msg in client.poll():
            if msg.get("type") == kind and all(msg.get(k) == v for k, v in match.items()):
                return msg
        time.sleep(0.005)
    raise AssertionError(f"timed out waiting for {kind} {match}")


def main():
    server = GameServer("127.0.0.1", 0, verbose=False).start()
    port = server.port

    # --- two clients connect and get different ids ---------------------------
    a = NetClient("127.0.0.1", port).connect()
    b = NetClient("127.0.0.1", port).connect()
    assert a.my_id != b.my_id
    wait_for(a, "join", id=b.my_id)
    print("ok  two clients connect and get different ids; the first is told about the second")

    # --- positions and speeds travel as JSON between clients -----------------
    a.send_state(1.5, -2.5, 7.0, 90.0)
    msg = wait_for(b, "state", id=a.my_id)
    assert (msg["x"], msg["z"], msg["speed"], msg["ry"]) == (1.5, -2.5, 7.0, 90.0)
    assert not [m for m in a.poll() if m["type"] == "state"], "a client must not get its own state back"
    print("ok  player position and speed reach the other client (and are not echoed back)")

    # --- RTT -------------------------------------------------------------------
    rtts = [a.ping_blocking() for _ in range(20)]
    assert all(r is not None for r in rtts) and max(rtts) < 200
    print(f"ok  ping/pong works (average RTT {sum(rtts) / len(rtts):.3f} ms on localhost)")

    # --- garbage input must not crash anything ---------------------------------
    raw = socket.create_connection(("127.0.0.1", port))
    raw.sendall(b"this is not json\n{broken\n[1,2,3]\n" + json.dumps({"type": "state", "x": "bad"}).encode() + b"\n")
    time.sleep(0.2)
    assert a.ping_blocking() is not None
    print("ok  malformed messages are ignored")

    # --- abrupt disconnect (connection reset, no goodbye) ----------------------
    raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))   # close() sends a reset
    raw_id = max(c for c in server.clients)
    raw.close()
    wait_for(a, "left", id=raw_id)
    print("ok  an abruptly killed client is removed and the others are told")

    # --- a normal client leaving ----------------------------------------------
    b.close()
    wait_for(a, "left", id=b.my_id)
    assert a.ping_blocking() is not None
    print("ok  a client closing normally is removed; the server keeps serving")

    # --- server still accepts new players after all that ------------------------
    c = NetClient("127.0.0.1", port).connect()
    a.send_state(3.0, 4.0, 1.0)
    wait_for(c, "state", id=a.my_id)
    assert len(server.clients) == 2
    print("ok  new clients can still join afterwards")

    # --- the client reports when the SERVER goes away ---------------------------
    server.stop()
    wait_for(a, "disconnected", timeout=3.0)
    assert not a.connected
    print("ok  clients notice when the server disappears (no crash, a 'disconnected' message)")

    c.close()
    a.close()
    print("\nAll network checks passed.")


if __name__ == "__main__":
    main()
