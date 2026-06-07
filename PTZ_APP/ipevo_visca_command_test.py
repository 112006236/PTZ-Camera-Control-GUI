#!/usr/bin/env python3
"""
Standalone VISCA command tester for comparing GUI/PTZ commands with IPEVO
continuous pan commands.

Examples:
  python3 ipevo_visca_command_test.py --ip 192.168.1.50 --port 52381 --profile ipevo --action sequence
  python3 ipevo_visca_command_test.py --ip 192.168.1.50 --port 52381 --profile gui --action left
  python3 ipevo_visca_command_test.py --ip 192.168.1.50 --port 52381 --profile auto --action all --raw
"""

import argparse
import socket
import time


IP_HEADER_PAN = "01 00 00 09 00 00 00 00"
IP_HEADER_QUERY = "01 00 00 05 00 00 00 00"


def packet(hex_string):
    return bytes.fromhex(hex_string)


def with_header(header, payload):
    return packet(f"{header} {payload}")


def maybe_raw(command, raw):
    return command[8:] if raw and len(command) > 8 else command


def gui_commands(speed="18"):
    return {
        "center": with_header(
            IP_HEADER_PAN,
            "81 01 06 02 12 12 00 00 00 00 00 00 00 00 FF",
        ),
        "left": with_header(
            IP_HEADER_PAN,
            f"81 01 06 02 {speed} 00 01 0A 07 09 00 00 00 00 FF",
        ),
        "right": with_header(
            IP_HEADER_PAN,
            f"81 01 06 02 {speed} 00 0E 07 01 08 00 00 00 00 FF",
        ),
        "stop": with_header(
            IP_HEADER_PAN,
            "81 01 06 01 08 08 03 03 FF",
        ),
        "query": with_header(
            IP_HEADER_QUERY,
            "81 09 06 12 FF",
        ),
    }


def auto_commands(speed="03"):
    return {
        "query": with_header(
            IP_HEADER_QUERY,
            "81 09 06 12 FF",
        ),
        "left": with_header(
            IP_HEADER_PAN,
            f"81 01 06 02 {speed} 00 01 0A 07 09 00 00 00 00 FF",
        ),
        "right": with_header(
            IP_HEADER_PAN,
            f"81 01 06 02 {speed} 00 0E 07 01 08 00 00 00 00 FF",
        ),
        "stop_primary": with_header(
            IP_HEADER_PAN,
            "81 01 06 01 01 01 01 03 FF",
        ),
        "stop": with_header(
            IP_HEADER_PAN,
            "81 01 06 01 08 08 03 03 FF",
        ),
    }


def ipevo_commands(pan_speed="08", tilt_speed="08"):
    return {
        "left": with_header(
            IP_HEADER_PAN,
            f"81 01 06 01 {pan_speed} {tilt_speed} 01 03 FF",
        ),
        "right": with_header(
            IP_HEADER_PAN,
            f"81 01 06 01 {pan_speed} {tilt_speed} 02 03 FF",
        ),
        "stop": with_header(
            IP_HEADER_PAN,
            f"81 01 06 01 {pan_speed} {tilt_speed} 03 03 FF",
        ),
        "query": with_header(
            IP_HEADER_QUERY,
            "81 09 06 12 FF",
        ),
    }


def get_commands(profile, speed, pan_speed, tilt_speed):
    if profile == "gui":
        return gui_commands(speed)
    if profile == "auto":
        return auto_commands(speed)
    if profile == "ipevo":
        return ipevo_commands(pan_speed, tilt_speed)
    raise ValueError(f"Unknown profile: {profile}")


def receive_response(sock, timeout):
    sock.settimeout(timeout)
    try:
        data, addr = sock.recvfrom(2048)
        return f"Response from {addr}: {data.hex(' ').upper()}"
    except socket.timeout:
        return "Response: no response before timeout"


def send(sock, ip, port, label, command, raw, timeout):
    payload = maybe_raw(command, raw)
    print(f"\nSending {label}")
    print(f"Packet: {payload.hex(' ').upper()}")
    sock.sendto(payload, (ip, port))
    print(receive_response(sock, timeout))


def send_stop(sock, ip, port, profile, commands, raw, timeout):
    if profile == "auto" and "stop_primary" in commands:
        send(sock, ip, port, "AUTO STOP primary", commands["stop_primary"], raw, timeout)
        time.sleep(0.1)
    send(sock, ip, port, f"{profile.upper()} STOP", commands["stop"], raw, timeout)


def run_action(sock, args, commands, action):
    if action in ("left", "right"):
        send(sock, args.ip, args.port, f"{args.profile.upper()} {action.upper()}",
             commands[action], args.raw, args.timeout)
        print(f"Moving for {args.duration:.2f}s, then sending stop...")
        time.sleep(args.duration)
        send_stop(sock, args.ip, args.port, args.profile, commands, args.raw, args.timeout)
        return

    if action == "stop":
        send_stop(sock, args.ip, args.port, args.profile, commands, args.raw, args.timeout)
        return

    if action in commands:
        send(sock, args.ip, args.port, f"{args.profile.upper()} {action.upper()}",
             commands[action], args.raw, args.timeout)
        return

    raise ValueError(f"Action {action!r} is not supported by profile {args.profile!r}")


def main():
    parser = argparse.ArgumentParser(
        description="Test current GUI/PTZ VISCA commands and IPEVO continuous commands."
    )
    parser.add_argument("--ip", required=True, help="Camera IP address")
    parser.add_argument("--port", type=int, default=52381, help="Camera UDP VISCA port")
    parser.add_argument(
        "--profile",
        choices=["gui", "auto", "ipevo"],
        default="ipevo",
        help="Command family to test",
    )
    parser.add_argument(
        "--action",
        choices=["left", "right", "stop", "center", "query", "sequence", "all"],
        default="sequence",
        help="Command or test sequence to run",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Strip the 8-byte VISCA-over-IP header before sending",
    )
    parser.add_argument(
        "--speed",
        default="03",
        help="Speed hex for GUI/AUTO pan commands, for example 03, 06, 12, 18",
    )
    parser.add_argument(
        "--pan-speed",
        default="08",
        help="Pan speed hex for IPEVO continuous commands",
    )
    parser.add_argument(
        "--tilt-speed",
        default="08",
        help="Tilt speed hex for IPEVO continuous commands",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=1.0,
        help="Seconds to move before automatic stop for left/right tests",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1.0,
        help="Seconds to wait for each UDP response",
    )
    parser.add_argument(
        "--bind-port",
        type=int,
        default=None,
        help="Optional local UDP port to bind. Usually leave unset.",
    )
    args = parser.parse_args()

    commands = get_commands(args.profile, args.speed, args.pan_speed, args.tilt_speed)
    framing = "RAW VISCA" if args.raw else "VISCA-over-IP"
    print(f"Target: {args.ip}:{args.port}")
    print(f"Profile: {args.profile}")
    print(f"Framing: {framing}")

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        if args.bind_port is not None:
            sock.bind(("0.0.0.0", args.bind_port))
            print(f"Bound local UDP port: {args.bind_port}")

        if args.action == "sequence":
            if "center" in commands:
                run_action(sock, args, commands, "center")
                time.sleep(0.5)
            if "query" in commands:
                run_action(sock, args, commands, "query")
                time.sleep(0.5)
            run_action(sock, args, commands, "left")
            time.sleep(0.5)
            run_action(sock, args, commands, "right")
            return

        if args.action == "all":
            for action in ("center", "query", "left", "right", "stop"):
                if action in commands or action == "stop":
                    run_action(sock, args, commands, action)
                    time.sleep(0.5)
            return

        run_action(sock, args, commands, args.action)


if __name__ == "__main__":
    main()
