import socket
import time
import cv2
import keyboard

SEND_IP = '192.168.1.168'
RECV_IP = '192.168.1.163'
PORT = 52381

VISCA_ABS_CENTER = bytes.fromhex("01 00 00 09 00 00 00 00 81 01 06 02 12 12 00 00 00 00 00 00 00 00 FF")
VISCA_ABS_LEFT = bytes.fromhex(f"01 00 00 09 00 00 00 00 81 01 06 02 06 00 01 0A 07 09 00 00 00 00 FF")
VISCA_ABS_RIGHT = bytes.fromhex(f"01 00 00 09 00 00 00 00 81 01 06 02 06 00 0E 07 01 08 00 00 00 00 FF")
VISCA_LEFT = bytes.fromhex(f"01 00 00 09 00 00 00 00 81 01 06 01 01 01 01 03 FF")
VISCA_STOP = bytes.fromhex(f"01 00 00 09 00 00 00 00 81 01 06 01 08 08 03 03 FF")
VISCA_QUERY_POS = bytes.fromhex("01 00 00 05 00 00 00 00 81 09 06 12 FF")

def main():
    last_state = None
    cap_ptz = cv2.VideoCapture(0)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(VISCA_ABS_CENTER, (SEND_IP, PORT))

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        while True:
            ret_ptz, frame = cap_ptz.read()
            if ret_ptz:
                cv2.imshow('rgb', frame)
                cv2.waitKey(1)
            sock.sendto(VISCA_QUERY_POS, (SEND_IP, PORT))
            if keyboard.is_pressed("left"):
                if last_state != "left":
                    sock.sendto(VISCA_ABS_LEFT, (SEND_IP, PORT))  
                    last_state = "left"
            elif keyboard.is_pressed("right"):
                if last_state != "right":
                    sock.sendto(VISCA_ABS_RIGHT, (SEND_IP, PORT))  
                    last_state = "right"      
            else:
                if last_state is not None:
                    sock.sendto(VISCA_LEFT, (SEND_IP, PORT))  
                    sock.sendto(VISCA_STOP, (SEND_IP, PORT))        
                    last_state = None
            time.sleep(0.03)

if __name__ == "__main__":
    main()