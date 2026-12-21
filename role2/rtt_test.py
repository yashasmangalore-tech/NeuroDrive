"""
rtt_test.py - measure the round-trip time (RTT) between a client and the server.

RTT = time from sending a ping until its pong comes back, measured with a
high-resolution clock (time.perf_counter) on the client.

    python server.py                       # terminal 1
    python rtt_test.py                     # terminal 2: 200 pings to 127.0.0.1:5555
    python rtt_test.py --local             # no separate server needed (starts one inside the script)
    python rtt_test.py --local --load      # also have a second player sending 60 states/s
    python rtt_test.py --host 192.168.1.20 --count 500    # another machine on your network

Results are printed and saved to results/rtt_results.txt.
"""
import argparse
import os
import statistics
import threading
import time

from net_client import NetClient
from server import GameServer


def percentile(sorted_values, p):
    k = (len(sorted_values) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def main():
    parser = argparse.ArgumentParser(description="Measure TCP round-trip time")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--count", type=int, default=200, help="number of pings")
    parser.add_argument("--interval", type=float, default=0.02, help="seconds between pings")
    parser.add_argument("--local", action="store_true", help="start a server inside this script")
    parser.add_argument("--load", action="store_true", help="add a second client sending 60 states/s")
    args = parser.parse_args()

    server = None
    if args.local:
        server = GameServer("127.0.0.1", 0, verbose=False).start()
        args.host, args.port = "127.0.0.1", server.port

    try:
        client = NetClient(args.host, args.port).connect()
    except ConnectionError as e:
        print(e)
        print("Start the server first (python server.py) or use --local.")
        return

    stop_load = threading.Event()
    if args.load:
        loader = NetClient(args.host, args.port).connect()

        def spam():
            t = 0.0
            while not stop_load.is_set():
                loader.send_state(t, t, 5.0, 0.0)
                t += 0.1
                time.sleep(1 / 60)
        threading.Thread(target=spam, daemon=True).start()

    for _ in range(10):                      # warm-up pings (not counted)
        client.ping_blocking()

    samples, lost = [], 0
    for _ in range(args.count):
        rtt = client.ping_blocking(timeout=1.0)
        if rtt is None:
            lost += 1
        else:
            samples.append(rtt)
        client.poll()                        # discard broadcast traffic so the queue stays small
        time.sleep(args.interval)

    stop_load.set()
    client.close()
    if server:
        server.stop()

    if not samples:
        print("No replies received.")
        return
    samples.sort()
    report = (
        f"RTT to {args.host}:{args.port}  ({'with' if args.load else 'without'} background traffic)\n"
        f"  pings sent : {args.count}   lost: {lost}\n"
        f"  min        : {samples[0]:.3f} ms\n"
        f"  average    : {statistics.mean(samples):.3f} ms\n"
        f"  median     : {statistics.median(samples):.3f} ms\n"
        f"  95th pct   : {percentile(samples, 95):.3f} ms\n"
        f"  max        : {samples[-1]:.3f} ms\n"
        f"  std dev    : {statistics.pstdev(samples):.3f} ms\n"
    )
    print(report)
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "rtt_results.txt"), "a") as f:
        f.write(report + "\n")
    print("Saved to results/rtt_results.txt")


if __name__ == "__main__":
    main()
