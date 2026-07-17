#!/usr/bin/env python3
"""
Standalone VISCA direction tester.

Examples:
  python3 visca_direction_test.py --ip 192.168.1.50 --port 52381 --mode ip --direction left
  python3 visca_direction_test.py --ip 192.168.1.50 --port 52381 --mode raw --direction right
"""

import argparse
import socket
import time


COMMANDS = {
    ("ip", "left"): bytes.fromhex(
        "01 00 00 09 00 00 00 00 81 01 06 01 08 08 01 03 FF"
    ),
    ("ip", "right"): bytes.fromhex(
        "01 00 00 09 00 00 00 00 81 01 06 01 08 08 02 03 FF"
    ),
    ("ip", "stop"): bytes.fromhex(
        "01 00 00 09 00 00 00 00 81 01 06 01 08 08 03 03 FF"
    ),
    ("raw", "left"): bytes.fromhex("81 01 06 01 08 08 01 03 FF"),
    ("raw", "right"): bytes.fromhex("81 01 06 01 08 08 02 03 FF"),
    ("raw", "stop"): bytes.fromhex("81 01 06 01 08 08 03 03 FF"),
}


def send_command(sock, ip, port, cmd, label, timeout):
    print(f"\nSending {label}: {cmd.hex(' ').upper()}")
    sock.sendto(cmd, (ip, port))
    sock.settimeout(timeout)
    try:
        data, addr = sock.recvfrom(1024)
        print(f"Response from {addr}: {data.hex(' ').upper()}")
    except socket.timeout:
        print("Response: no response before timeout")


def main():
    parser = argparse.ArgumentParser(description="Test VISCA left/right movement commands.")
    parser.add_argument("--ip", required=True, help="PTZ camera IP address")
    parser.add_argument("--port", type=int, default=52381, help="VISCA UDP port")
    parser.add_argument(
        "--mode",
        choices=["ip", "raw", "both"],
        default="ip",
        help="Command framing to test",
    )
    parser.add_argument(
        "--direction",
        choices=["left", "right", "both"],
        default="left",
        help="Direction to test",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="Seconds to move before sending stop",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1.0,
        help="Seconds to wait for each UDP response",
    )
    args = parser.parse_args()

    modes = ["ip", "raw"] if args.mode == "both" else [args.mode]
    directions = ["left", "right"] if args.direction == "both" else [args.direction]

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for mode in modes:
            for direction in directions:
                label = f"{mode.upper()} {direction.upper()}"
                send_command(
                    sock,
                    args.ip,
                    args.port,
                    COMMANDS[(mode, direction)],
                    label,
                    args.timeout,
                )
                print(f"Moving for {args.duration:.2f}s...")
                time.sleep(args.duration)
                send_command(
                    sock,
                    args.ip,
                    args.port,
                    COMMANDS[(mode, "stop")],
                    f"{mode.upper()} STOP",
                    args.timeout,
                )
                time.sleep(0.5)


if __name__ == "__main__":
    main()
