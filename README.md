# Dobot AI Control System

An intelligent control system for the Dobot Magician Lite that integrates computer vision and Large Language Models (LLMs) to perform autonomous pick-and-place tasks. This project allows users to issue natural language commands (e.g., "stack the red block on the blue block"), which are interpreted by a Google Gemini agent to generate and execute precise robotic motion plans.

## Features

*   **Natural Language Control**: Uses Google's Gemini 2.5 Flash model to convert user text prompts into robotic action sequences.
*   **Computer Vision**: Real-time detection of colored blocks (Red, Green, Blue, Yellow) using OpenCV.
*   **Automatic Calibration**: Uses ArUco markers to map camera pixel coordinates to the robot's physical coordinate system (Homography).
*   **Multi-Threaded Architecture**: Runs camera streaming and AI agent processing in parallel for responsive feedback.
*   **Dynamic Planning**: Supports complex tasks like stacking, sorting, and relative placement ("to the left of", "above").

## Hardware Requirements

*   **Dobot Magician Lite** Robotic Arm
*   **Webcam** (USB, mounted above the workspace)
*   **Colored Blocks** (Red, Green, Blue, Yellow)
*   **ArUco Markers** (4x4, IDs 0-3) for calibration

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_folder>
    ```

2.  **Install dependencies:**
    ```bash
    pip install opencv-python numpy pydobotplus pyserial google-genai
    ```

3.  **Environment Setup:**
    Set your Google Gemini API key as an environment variable (required for `agent.py`):
    ```bash
    export GOOGLE_API_KEY="your_api_key_here"
    ```

## Usage

### 1. Calibration (First Run)
Before running the main agent, you must calibrate the coordinate system so the robot knows where the camera pixels are in real life.
1.  Place the 4 ArUco markers at the corners of your workspace.
2.  Run the calibration script:
    ```bash
    python transform_modular.py
    ```
3.  Ensure all 4 markers are detected. The script will save the transformation matrix to `data/transform.npy`.

### 2. Running the Agent
Start the main application to control the robot:
```bash
python test_main.py
```
*   **Camera Window**: Displays the live feed with detected blocks, their coordinates, and orientation angles.
*   **Agent Logic**: The system will capture the scene, send the state to the Gemini agent, generate a motion plan, and execute it on the Dobot.

## Project Structure

*   **`test_main.py`**: The main entry point. Orchestrates the camera stream thread and the background agent processing thread.
*   **`agent.py`**: The core AI logic. Sends workspace data to Google Gemini and parses the returned JSON plan into actionable steps.
*   **`camera.py`**: Handles block detection, color filtering (HSV), and contour analysis to find block centers and angles.
*   **`transform_modular.py`**: Calibration utility. Uses ArUco markers to compute and save the homography matrix (`data/transform.npy`).
*   **`dobot_functions.py`**: Helper functions for controlling the Dobot Magician Lite (move, suck, rotate).
*   **`image_json_generator.py`**: Processes the current camera frame into a structured JSON file (`image_data.json`) representing the world state for the AI.
*   **`data/`**: Directory for storing runtime data (`image_data.json`, `planned_actions.json`, `transform.npy`).

## Troubleshooting

*   **Camera not opening?** Check the index in `cv2.VideoCapture(0)`. You may need to change `0` to `1` if you have multiple cameras.
*   **Blocks not detected?** Adjust the HSV color ranges in `camera.py` or `colour_functions.py` to match lighting conditions.
*   **Robot misses the target?** Re-run `transform_modular.py` to update the calibration matrix. Ensure the camera has not moved since calibration.

## License

[MIT License](LICENSE)
