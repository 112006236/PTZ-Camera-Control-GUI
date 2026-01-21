import socket
import time

# =========================
# Camera Network Settings
# =========================
CAMERA_IP = "192.168.1.50"
PORT = 1259            # Common VISCA-over-IP port (sometimes 52381)
LOCAL_IP = "0.0.0.0"

# =========================
# VISCA Commands (hex)
# =========================

# Absolute Pan/Tilt Center
VISCA_ABS_CENTER = bytes.fromhex(
    "01 00 00 09 00 00 00 00 "
    "81 01 06 02 12 12 00 00 00 00 00 00 00 00 FF"
)

# Query Pan/Tilt Position
VISCA_QUERY_POS = bytes.fromhex(
    "01 00 00 05 00 00 00 00 "
    "81 09 06 12 FF"
)

def visca_pan_left(speed_hex="10"):
    return bytes.fromhex(
        f"01 00 00 09 00 00 00 00 "
        f"81 01 06 02 {speed_hex} 00 01 0A 07 09 00 00 00 00 FF"
    )

def visca_pan_right(speed_hex="10"):
    return bytes.fromhex(
        f"01 00 00 09 00 00 00 00 "
        f"81 01 06 02 {speed_hex} 00 0E 07 01 08 00 00 00 00 FF"
    )

def visca_stop():
    return bytes.fromhex(
        "01 00 00 09 00 00 00 00 "
        "81 01 06 01 08 08 03 03 FF"
    )

# =========================
# VISCA Socket
# =========================
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((LOCAL_IP, PORT))
sock.settimeout(1.0)

def send(cmd, label=""):
    sock.sendto(cmd, (CAMERA_IP, PORT))
    print(f"→ Sent {label}")

def receive():
    try:
        data, _ = sock.recvfrom(1024)
        print("← Reply:", data.hex())
    except socket.timeout:
        print("← No response")

# =========================
# Test Sequence
# =========================
print("VISCA PTZ Test Started")

send(VISCA_ABS_CENTER, "CENTER")
time.sleep(2)
receive()

send(visca_pan_left("18"), "PAN LEFT")
time.sleep(2)
send(visca_stop(), "STOP")
receive()

send(visca_pan_right("18"), "PAN RIGHT")
time.sleep(2)
send(visca_stop(), "STOP")
receive()

send(VISCA_QUERY_POS, "QUERY POSITION")
receive()

print("Test Finished")
sock.close()
