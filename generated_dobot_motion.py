from dobot_functions import move, start_suck, stop_suck, rotate, home, close
import time
from serial.tools import list_ports
from pydobot import Dobot

print(list_ports.comports())
port = list_ports.comports()[-1].device
print(f'Connecting to Dobot on port: {port}')
device = Dobot(port=port)


device.move_to(240, 0, 150, 0)
time.sleep(2)
# Pick yellow block id 1
(x, y, z, r, j1, j2, j3, j4) = device.pose()
device.move_to(235, -7, 150, r=r)
time.sleep(1)
(x, y, z, r, j1, j2, j3, j4) = device.pose()
device.move_to(235, -7, -50, r=r)
time.sleep(2)
device.suck(True)
time.sleep(1)
(x, y, z, r, j1, j2, j3, j4) = device.pose()
device.move_to(235, -7, 150, r=r)
time.sleep(1)
# Place block
(x, y, z, r, j1, j2, j3, j4) = device.pose()
device.move_to(310, 67, 150, r=-4.32)
time.sleep(1)
(x, y, z, r, j1, j2, j3, j4) = device.pose()
device.move_to(310, 67, -40, r=-4.32)
time.sleep(2)
device.suck(False)
time.sleep(1)
(x, y, z, r, j1, j2, j3, j4) = device.pose()
device.move_to(310, 67, 150, r=-4.32)
time.sleep(1)
device.move_to(240, 0, 150, 0)
time.sleep(2)
device.close()
