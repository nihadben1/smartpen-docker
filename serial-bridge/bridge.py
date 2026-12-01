import serial
import socket
import time
import sys

COM_PORT  = "COM3"      # ← Change to your Arduino COM port
BAUD_RATE = 9600
TCP_HOST  = "127.0.0.1"
TCP_PORT  = 9000
RECONNECT_DELAY = 3     # seconds between reconnect attempts

def connect_serial():
    while True:
        try:
            ser = serial.Serial(COM_PORT, BAUD_RATE, timeout=1)
            print(f"[bridge] Serial connected: {COM_PORT}")
            return ser
        except serial.SerialException as e:
            print(f"[bridge] Serial error: {e} — retrying in {RECONNECT_DELAY}s")
            time.sleep(RECONNECT_DELAY)

def connect_tcp():
    while True:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect((TCP_HOST, TCP_PORT))
            print(f"[bridge] TCP connected: {TCP_HOST}:{TCP_PORT}")
            return sock
        except ConnectionRefusedError:
            print(f"[bridge] TCP not ready — retrying in {RECONNECT_DELAY}s")
            time.sleep(RECONNECT_DELAY)

def run():
    ser  = connect_serial()
    sock = connect_tcp()
    print("[bridge] Forwarding serial → TCP …")
    try:
        while True:
            line = ser.readline()
            if line:
                sock.sendall(line)
    except (serial.SerialException, BrokenPipeError, OSError) as e:
        print(f"[bridge] Connection lost: {e}. Reconnecting …")
        ser.close()
        sock.close()
        run()           # restart automatically

if __name__ == "__main__":
    run()