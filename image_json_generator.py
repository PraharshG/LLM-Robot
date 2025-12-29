from colour_functions import detect_red, detect_green, detect_blue, detect_yellow
from camera import get_blocks_angles_and_centers_color
import numpy as np
import json
import os
import cv2


Z_PICKUP = -50
Z_PLACE_ON = -40

# Merge distance threshold (in pixels) - adjust based on your block size
MERGE_DISTANCE_THRESHOLD = 40


def image_to_world(points_xy, H):
    pts = np.array(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    pts_h = cv2.perspectiveTransform(pts, H)
    pts_h = pts_h.reshape(-1, 2)
    return [tuple(map(float, p)) for p in pts_h]


def classify_color_for_center(center, red_centers, green_centers, blue_centers, yellow_centers, max_dist=30):
    x, y = center
    candidates = []
    for c in red_centers:
        candidates.append(("red", np.hypot(c[0] - x, c[1] - y)))
    for c in green_centers:
        candidates.append(("green", np.hypot(c[0] - x, c[1] - y)))
    for c in blue_centers:
        candidates.append(("blue", np.hypot(c[0] - x, c[1] - y)))
    for c in yellow_centers:
        candidates.append(("yellow", np.hypot(c[0] - x, c[1] - y)))

    if not candidates:
        return None
    color, dist = min(candidates, key=lambda t: t[1])
    if dist > max_dist:
        return None
    return color


def merge_nearby_blocks(blocks, merge_threshold=MERGE_DISTANCE_THRESHOLD):
    """
    Merge blocks of the same color that are within merge_threshold pixels of each other.
    Returns a list of merged blocks.
    """
    if not blocks:
        return []
    
    # Group blocks by color
    blocks_by_color = {}
    for block in blocks:
        color = block["color"]
        if color not in blocks_by_color:
            blocks_by_color[color] = []
        blocks_by_color[color].append(block)
    
    merged_blocks = []
    
    # Process each color group
    for color, color_blocks in blocks_by_color.items():
        # Track which blocks have been merged
        used = [False] * len(color_blocks)
        
        for i, block in enumerate(color_blocks):
            if used[i]:
                continue
            
            # Start a new cluster with this block
            cluster = [block]
            used[i] = True
            
            # Find all blocks within merge_threshold of any block in the cluster
            changed = True
            while changed:
                changed = False
                for j, other_block in enumerate(color_blocks):
                    if used[j]:
                        continue
                    
                    # Check distance from other_block to any block in cluster
                    for cluster_block in cluster:
                        dist = np.hypot(
                            cluster_block["center_img"][0] - other_block["center_img"][0],
                            cluster_block["center_img"][1] - other_block["center_img"][1]
                        )
                        if dist <= merge_threshold:
                            cluster.append(other_block)
                            used[j] = True
                            changed = True
                            break
            
            # Merge cluster into a single block
            if cluster:
                # Average position and angle
                avg_center_x = np.mean([b["center_img"][0] for b in cluster])
                avg_center_y = np.mean([b["center_img"][1] for b in cluster])
                avg_angle = np.mean([b["angle"] for b in cluster])
                
                # Use world coordinates from the cluster center
                world_x, world_y = image_to_world([(avg_center_x, avg_center_y)], 
                                                  blocks[0]["homography"])[0]
                distance_from_origin = np.sqrt((world_x - 240)**2 + world_y**2)
                
                merged_block = {
                    "color": color,
                    "world_x": world_x,
                    "world_y": world_y,
                    "world_z": Z_PICKUP,
                    "angle_deg": avg_angle,
                    "distance": distance_from_origin,
                    "num_merged": len(cluster)  # Track how many were merged
                }
                merged_blocks.append(merged_block)
    
    return merged_blocks


def create_image_json(cap, output_json_path="data/image_data.json", image_path="images/current_frame.jpg", homography_path="data/transform.npy"):

    # Save image from capture device
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read frame from camera")
    cv2.imwrite(image_path, frame)

    H = np.load(homography_path)
    if H.shape != (3, 3):
        raise ValueError("Homography matrix must be 3x3")

    # HSV ranges for all colors
    ranges = {
        "red1": (np.array([0, 100, 100]), np.array([10, 255, 255])),
        "red2": (np.array([170, 100, 100]), np.array([179, 255, 255])),
        "green": (np.array([40, 50, 50]), np.array([80, 255, 255])),
        "blue": (np.array([100, 100, 100]), np.array([130, 255, 255])),
        "yellow": (np.array([15, 100, 100]), np.array([40, 255, 255]))
    }

    # Detect blocks per color using the new color-specific function
    blocks_red1 = get_blocks_angles_and_centers_color(frame, *ranges["red1"])
    blocks_red2 = get_blocks_angles_and_centers_color(frame, *ranges["red2"])
    blocks_red = blocks_red1 + blocks_red2
    blocks_green = get_blocks_angles_and_centers_color(frame, *ranges["green"])
    blocks_blue = get_blocks_angles_and_centers_color(frame, *ranges["blue"])
    blocks_yellow = get_blocks_angles_and_centers_color(frame, *ranges["yellow"])

    # For classification, collect centers from each detected color block list
    red_centers = [b["center"] for b in blocks_red]
    green_centers = [b["center"] for b in blocks_green]
    blue_centers = [b["center"] for b in blocks_blue]
    yellow_centers = [b["center"] for b in blocks_yellow]

    # Combine all blocks to classify color
    all_blocks = blocks_red + blocks_green + blocks_blue + blocks_yellow

    output_blocks_unmerged = []

    for b in all_blocks:
        center_img = b["center"]
        angle = float(b["angle"])

        # Classify color by nearest detected center from masks
        color = classify_color_for_center(
            center_img,
            red_centers,
            green_centers,
            blue_centers,
            yellow_centers
        )
        if color is None:
            continue

        # Store with image center for later merging
        output_blocks_unmerged.append({
            "color": color,
            "center_img": center_img,
            "angle": angle,
            "homography": H
        })

    # Merge nearby blocks of the same color
    output_blocks = merge_nearby_blocks(output_blocks_unmerged, merge_threshold=MERGE_DISTANCE_THRESHOLD)

    # Re-assign IDs after merging
    color_counts = {"red": 0, "green": 0, "blue": 0, "yellow": 0}
    for block in output_blocks:
        color_counts[block["color"]] += 1
        block["id"] = color_counts[block["color"]]

    # Sort by color and ID
    output_blocks.sort(key=lambda d: (d["color"], d["id"]))

    data = {
        "image": os.path.basename(image_path),
        "homography_file": os.path.basename(homography_path),
        "blocks": output_blocks
    }

    blocks = data["blocks"]
    for block in blocks:
        block['world_x'] = block['world_x'] + 16  # Adjust for camera offset

    data["blocks"] = blocks

    with open(output_json_path, "w") as f:
        json.dump(data, f, indent=2)

    

    return data