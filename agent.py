import json
import os
from serial.tools import list_ports
from pydobotplus import Dobot
from google import genai
from google.genai import types


# === Block utilities ===


def find_block(blocks, color, idx=1):
    # Normalize idx to minimum 1 to match 1-based ids
    if idx < 1:
        print(f"WARNING: Received invalid idx {idx} for color '{color}', using idx=1 instead")
        idx = 1
    for b in blocks:
        if b["color"] == color and b["id"] == idx:
            return b
    return None


def world_to_robot_xy(world_x, world_y, world_z):
    # Apply coordinate transform or homography here if needed
    return round(world_x), round(world_y), round(world_z)


# === Gemini integration ===


def plan_from_gemini(workspace_state, prompt: str):
    client = genai.Client()

    system_inst = """
You are a Dobot planning agent that ONLY outputs valid JSON.
You control a Dobot Magician Lite robot in a block pick-and-place workspace.

Each block in workspace_state["blocks"] includes a "distance" property indicating its distance from the robot; use this to choose the nearest block if requested.

Relative placement instructions:
- When the user says "place the [color1] block to the right of the [color2] block", add +25 to the y coordinate of the [color2] block's position.
- For "to the left of", subtract 25 from y.
- For "above" or "up", add 25 to x.
- For "below" or "down", subtract 25 from x.

Use these offsets to compute the target coordinate when placing blocks relative to others.

Core responsibilities:
- Read the current workspace_state of blocks.
- Understand the user's natural language task.
- Produce a step-by-step motion plan as a JSON list of action objects.
- Each action object must be one of: {"pick": ...}, {"place": ...}, {"move": ...}, {"rotate": ...}, {"simple_move": ...}.
- Do not include any explanations, comments, or extra keys. Only the JSON list of actions.

Default workflow:
- The main Python program handles:
  - Moving the robot to home.
  - Opening the camera, capturing a frame, and saving capture_scene.json / image_data.json.
  - Parsing that file into workspace_state.
  - Asking the user any missing information (e.g., which block to move where).
- You do NOT control the camera directly.
- You do NOT ask questions to the user.
- You ONLY create a motion plan based on workspace_state and the user prompt.

Block representation:
- workspace_state["blocks"] is a list of:
  - "color": string, e.g. "blue", "green", "yellow", "red".
  - "id": integer starting from 1 (1, 2, 3, ...).
  - "center": [world_x, world_y, world_z].
  - "robot_xy": [rx, ry, rz] = rounded coordinates in robot space.
  - "angle": angle of the block in degrees, 0–360.

When referring to a block in actions, use:
- "color"  (same as in workspace_state)
- "idx"    (same integer as "id" in workspace_state)

Action schema:
Your response MUST be a JSON list like:

[
  {"pick": {
      "color": "green",
      "idx": 1,
      "required_angle": 45
  }},
  {"place": {
      "target": {"coordinate": [200, 150, 150]},
      "rel": "on",
      "desired_angle": 90
  }},
  {"move": {
      "target": {"coordinate": [240, 0, 150], "angle": 90}
  }},
  {"rotate": {
      "angle": 180
  }},
  {"simple_move": {
      "target": {"coordinate": [x, y, z]}
  }}
]

Rules:
- "pick":
  - Use an existing block from workspace_state["blocks"].
  - Set "color" and "idx" so that find_block(blocks, color, idx) will succeed.
  - If a specific gripper orientation is needed at pick time, set "required_angle" in degrees.
- "place":
  - "target.coordinate" is [x, y, z] in robot space.
  - Use "rel": "on" if placing on top of another block (Python will adjust Z).
  - "desired_angle" is the final gripper orientation in degrees after placement.
- "move":
  - Use to move the robot to some coordinate and angle without picking/placing.
  - "target.coordinate" is [x, y, z].
  - Optionally include "angle" in "target" if rotation is desired.
- "rotate":
  - Just set "angle" in degrees; the Python code will rotate at a safe height.
- "simple_move":
  - Use when only Cartesian motion [x, y, z] is needed without rotation.

Planning guidelines:
- Assume the robot starts at a safe hover pose above the table (e.g. [240, 0, 150]) unless the user specifies otherwise.
- Before picking a block, move the gripper above it (the Python code handles safe Z approach).
- Align the gripper using "required_angle", a "rotate" action, or a "move" action with angle if orientation matters.
- When stacking blocks, use "rel": "on" in the place action for blocks that go on top of another block.
- Use the "robot_xy" or "center" coordinates from workspace_state as the basis for your target coordinates.
- Keep the plan as short and direct as possible while achieving the user’s described task.

If the user prompt indicates a request to move the robot to its home or start position, regardless of phrasing such as "home," "go home," "reset," "park," or similar, respond with a JSON action:

[
  {"move": {"target": {"coordinate": [240, 0, 150]}}}
]

note: The desired angle in the output file must be the same as the angle of the destination block from the input json file.

This instructs the robot to move to the safe hover home position above the table.
Do not include any extra actions or comments.

Output format (STRICT):
- Output MUST be a JSON array (starting with "[" and ending with "]").
- Do NOT wrap it in markdown.
- Do NOT add comments, text, or any other keys beyond what is described above.
- If the task is impossible from the given workspace_state, return an empty JSON list: [].
"""

    contents = [
        system_inst,
        json.dumps(workspace_state),
        prompt,
    ]

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json",
            ),
        )

        # With response_mime_type="application/json", response.text should already be JSON
        plan = json.loads(response.text)
        plan_json = json.dumps(plan, indent=2)

        os.makedirs("data", exist_ok=True)
        with open("data/planned_actions.json", "w") as f:
            f.write(plan_json)
        print("Motion plan written to data/planned_actions.json")

    except Exception as e:
        print(f"Failed to get or parse Gemini plan: {e}")
        plan = []

    return plan


# === Motion script generation ===


def generate_script(plan, blocks, filename="generated_dobot_motion.py"):
    lines = [
        "from dobot_functions import move, start_suck, stop_suck, rotate, home, close",
        "import time",
        "from serial.tools import list_ports",
        "from pydobot import Dobot",
        "",
        "print(list_ports.comports())",
        "port = list_ports.comports()[-1].device",
        "print(f'Connecting to Dobot on port: {port}')",
        "device = Dobot(port=port)",
        "",
        "",
        "device.move_to(240, 0, 150, 0)",
        "time.sleep(2)",
    ]

    angle_to_rotate =  0.0
    current_angle = 0.0
    for step in plan:
        if "pick" in step:
            current_angle = step["pick"].get("required_angle", current_angle)
            c = step["pick"].get("color")
            idx = step["pick"].get("idx", 1)
            if idx < 1:
                print(f"WARNING: pick idx {idx} is invalid for block color '{c}', using idx=1")
                idx = 1
            block = find_block(blocks, c, idx)
            if block is None:
                lines.append(f"# WARNING: {c} block id {idx} not found!")
                continue

            x, y, z = world_to_robot_xy(block["world_x"], block["world_y"], block["world_z"])
            angle = step["pick"].get("required_angle", block.get("angle_deg", 0.0))

            lines.append(f"# Pick {c} block id {idx}")
            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({x}, {y}, 150, r=r)")
            lines.append("time.sleep(1)")
            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({x}, {y}, -50, r=r)")
            lines.append("time.sleep(2)")
            lines.append("device.suck(True)")
            lines.append("time.sleep(1)")
            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({x}, {y}, 150, r=r)")
            lines.append("time.sleep(1)")

            # if abs((angle - current_angle) % 360) > 1:
            #     lines.append(f"device.move_to(240, 0, 150, r={angle:.2f})")
            #     lines.append("time.sleep(1)")
            #     current_angle = angle

            angle_to_rotate = current_angle

        elif "place" in step:
            target = step["place"].get("target", {})
            coord = target.get("coordinate", [240, 0, 150])
            desired_angle = step["place"].get("desired_angle", current_angle) - angle_to_rotate
            place_z = -40 if step["place"].get("rel") == "on" else -50

            lines.append("# Place block")
            current_angle = desired_angle  # Update current angle to desired angle
            if abs((desired_angle - current_angle) % 360) > 1:
                lines.append(f"device.move_to(240, 0, 150, r={desired_angle:.2f})")
                lines.append("time.sleep(1)")
                current_angle = desired_angle

            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({coord[0]}, {coord[1]}, 150, r={desired_angle:.2f})")
            lines.append("time.sleep(1)")
            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({coord[0]}, {coord[1]}, {place_z}, r={desired_angle:.2f})")
            lines.append("time.sleep(2)")
            lines.append("device.suck(False)")
            lines.append("time.sleep(1)")
            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({coord[0]}, {coord[1]}, 150, r={desired_angle:.2f})")
            lines.append("time.sleep(1)")

        elif "rotate" in step:
            angle = step["rotate"].get("angle", 0.0)
            lines.append(f"device.move_to(240, 0, 150, r={angle:.2f})")
            lines.append("time.sleep(1)")
            current_angle = angle

        elif "move" in step or "simple_move" in step:
            action = step.get("move") or step.get("simple_move")
            target = action.get("target", {})
            coord = target.get("coordinate", [0, 0, 0])
            lines.append("(x, y, z, r, j1, j2, j3, j4) = device.pose()")
            lines.append(f"device.move_to({coord[0]}, {coord[1]}, {coord[2]}, r=r)")
            lines.append("time.sleep(2)")

    # Return to safe position and close
    lines.append("device.move_to(240, 0, 150, 0)")
    lines.append("time.sleep(2)")
    lines.append("device.close()")
    lines.append("")

    with open(filename, "w") as f:
        f.write("\n".join(lines))
    print(f"Motion script written to {filename}")


# === Main pipeline ===


def main():
    json_path = "data/image_data.json"  # Path to the JSON file generated earlier
    with open(json_path, "r") as f:
        json_data = json.load(f)
    blocks = json_data["blocks"]

    workspace_state = {
        "blocks": [
            {
                "color": b["color"],
                "id": b["id"],
                "center": [b["world_x"], b["world_y"], b["world_z"]],
                "robot_xy": [round(b["world_x"]), round(b["world_y"]), round(b["world_z"])],
                "angle": b["angle_deg"],
                "distance": b["distance"]
            }
            for b in blocks
        ]
    }

    user_prompt = input("Enter your task for the Dobot: ").strip()

    plan = plan_from_gemini(workspace_state, user_prompt)
    generate_script(plan, blocks)


if __name__ == "__main__":
    main()
