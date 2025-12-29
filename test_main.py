from image_json_generator import create_image_json
from camera import draw_blocks_with_angles, get_blocks_angles_and_centers_color
from agent import main as agent_main
import subprocess as sp
import time
import os
import cv2
import threading
from serial.tools import list_ports
from pydobotplus import Dobot
import numpy as np
import json


print(list_ports.comports())
port = list_ports.comports()[-1].device
print(f'Connecting to Dobot on port: {port}')
device = Dobot(port=port)
device.move_to(240,0,150)
device.close()


# Global variables
camera_running = threading.Event()
json_data = None
latest_frame = None
frame_lock = threading.Lock()


def agent_processing_thread():
    """Runs agent processing in background thread"""
    global json_data
    
    # Step 1: Create image JSON data
    print("Generating image JSON...")
    cap = cv2.VideoCapture(0)
    json_data = create_image_json(cap=cap)
    cap.release()
    
    json_file = "data/image_data.json"
    timeout = 5
    while not os.path.exists(json_file) and timeout > 0:
        time.sleep(0.5)
        timeout -= 0.5
    
    if not os.path.exists(json_file):
        print("Warning: JSON file not created")
    
    # Step 2: Run the agent to generate motion script
    print("Running agent...")
    agent_main()
    
    python_file = "generated_motion_script.py"
    timeout = 15
    while not os.path.exists(python_file) and timeout > 0:
        time.sleep(0.5)
        timeout -= 0.5
    
    if os.path.exists(python_file):
        print("Motion script generated")
    else:
        print("Warning: Motion script not generated")
    
    # Step 3: Optionally run the generated motion script
    script_path = "generated_dobot_motion.py"
    if os.path.exists(script_path):
        print(f"Running motion script: {script_path}")
        sp.Popen(["python3", script_path])
    else:
        print("No motion script found")


def camera_stream_main():
    """Runs continuous camera stream with block detection visualization in MAIN thread"""
    global latest_frame
    
    cap = cv2.VideoCapture(0)
    
    homography_path = "data/transform.npy"
    H = np.load(homography_path)
    
    ranges = {
        "red1": (np.array([0, 100, 100]), np.array([10, 255, 255])),
        "red2": (np.array([170, 100, 100]), np.array([179, 255, 255])),
        "green": (np.array([40, 50, 50]), np.array([80, 255, 255])),
        "blue": (np.array([100, 100, 100]), np.array([130, 255, 255])),
        "yellow": (np.array([15, 100, 100]), np.array([40, 255, 255]))
    }
    
    print("Camera stream started. Press 'q' in window to quit stream.")
    
    while camera_running.is_set():
        ret, frame = cap.read()
        if not ret:
            continue
            
        # Detect all blocks
        blocks_red1 = get_blocks_angles_and_centers_color(frame, *ranges["red1"])
        blocks_red2 = get_blocks_angles_and_centers_color(frame, *ranges["red2"])
        blocks_red = blocks_red1 + blocks_red2
        blocks_green = get_blocks_angles_and_centers_color(frame, *ranges["green"])
        blocks_blue = get_blocks_angles_and_centers_color(frame, *ranges["blue"])
        blocks_yellow = get_blocks_angles_and_centers_color(frame, *ranges["yellow"])
        
        all_blocks = [
            (blocks_red, (0, 0, 255), (0, 255, 255)),      # Red boxes, yellow text
            (blocks_green, (0, 255, 0), (255, 255, 0)),    # Green boxes, cyan text
            (blocks_blue, (255, 0, 0), (255, 255, 0)),     # Blue boxes, cyan text
            (blocks_yellow, (0, 255, 255), (255, 0, 255))  # Yellow boxes, magenta text
        ]
        
        # Draw detections
        display_frame = draw_blocks_with_angles(frame, all_blocks)
        
        # Add text overlays for coordinates and distances
        for blocks_list, _, _ in all_blocks:
            for block in blocks_list:
                center = block["center"]
                angle = block["angle"]
                
                # Determine block color by checking which list it belongs to
                if block in blocks_red:
                    color = "red"
                elif block in blocks_green:
                    color = "green"
                elif block in blocks_blue:
                    color = "blue"
                elif block in blocks_yellow:
                    color = "yellow"
                else:
                    color = "unknown"
                
                # Convert to world coordinates
                world_pt = cv2.perspectiveTransform(
                    np.array([[[center[0], center[1]]]], dtype=np.float32), H
                )[0][0]
                distance = np.sqrt((world_pt[0]-240)**2 + world_pt[1]**2)
                
                # Add text overlay
                text = f"{color}: ({world_pt[0]:.1f},{world_pt[1]:.1f}) {angle:.1f}° D:{distance:.1f}"
                cv2.putText(display_frame, text, (int(center[0]), int(center[1])-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        with frame_lock:
            latest_frame = display_frame.copy()
        
        # Display in main thread (required for macOS)
        cv2.imshow('Dobot Block Detection', display_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            camera_running.clear()
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Start camera stream flag
    camera_running.set()
    
    # Start agent processing in background thread
    agent_thread = threading.Thread(target=agent_processing_thread, daemon=True)
    agent_thread.start()
    
    # Run camera stream in MAIN thread (required for macOS OpenCV)
    camera_stream_main()
    
    # Wait for agent thread to complete
    print("Camera stream ended. Waiting for agent processing to complete...")
    agent_thread.join(timeout=10)
    print("Program complete.")
    agent_thread.join()
