from serial.tools import list_ports
from pydobotplus import Dobot
import time

print(list_ports.comports())
port = list_ports.comports()[-1].device
print(f"Connecting to Dobot on port: {port}")
device = Dobot(port=port)

def move(x, y, z):
    device.move_to(x, y, z, wait=True)
    # time.sleep(0.5)

def start_suck():
    device.suck(True)
    # time.sleep(0.5)

def stop_suck():
    device.suck(False)
    # time.sleep(0.5)

def rotate(angle):
    device.move_to(0, 0, 0, angle, wait=True)
    # time.sleep(0.5)

def home():
    device.move_to(240,0,150, wait=True)
    # time.sleep(1)

def close():
    device.close()