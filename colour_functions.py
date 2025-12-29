import cv2
import numpy as np

def create_mask(hsv, lower, upper):
    """
    Create a binary mask for a given color range.
    
    Args:
        hsv: HSV image
        lower: Lower HSV bound (numpy array)
        upper: Upper HSV bound (numpy array)
        
    Returns:
        Binary mask
    """
    mask = cv2.inRange(hsv, lower, upper)
    
    # Apply morphological operations to remove noise
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return mask


def get_centers_from_mask(mask, min_area=300):
    """
    Calculate the centers of all contours in a mask.
    
    Args:
        mask: Binary mask
        min_area: Minimum contour area to consider (default: 300)
        
    Returns:
        List of center coordinates [(x1, y1), (x2, y2), ...]
    """
    centers = []
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # Filter out small contours (noise)
        if area > min_area:
            # Calculate moments to find center
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centers.append((cx, cy))
    
    return centers


def detect_red(frame, min_area=300):
    """
    Detect all red objects and return their centers.
    
    Args:
        frame: Input BGR image frame
        min_area: Minimum area to consider as valid object
        
    Returns:
        List of center coordinates [(x1, y1), (x2, y2), ...]
    """
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Red spans two ranges in HSV
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([179, 255, 255])
    
    # Create masks for both ranges
    mask1 = create_mask(hsv, lower_red1, upper_red1)
    mask2 = create_mask(hsv, lower_red2, upper_red2)
    
    # Combine masks
    mask = cv2.bitwise_or(mask1, mask2)
    
    return get_centers_from_mask(mask, min_area)


def detect_green(frame, min_area=300):
    """
    Detect all green objects and return their centers.
    
    Args:
        frame: Input BGR image frame
        min_area: Minimum area to consider as valid object
        
    Returns:
        List of center coordinates [(x1, y1), (x2, y2), ...]
    """
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define green range
    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])
    
    # Create mask
    mask = create_mask(hsv, lower_green, upper_green)
    
    return get_centers_from_mask(mask, min_area)


def detect_blue(frame, min_area=300):
    """
    Detect all blue objects and return their centers.
    
    Args:
        frame: Input BGR image frame
        min_area: Minimum area to consider as valid object
        
    Returns:
        List of center coordinates [(x1, y1), (x2, y2), ...]
    """
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define blue range
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])
    
    # Create mask
    mask = create_mask(hsv, lower_blue, upper_blue)
    
    return get_centers_from_mask(mask, min_area)


def detect_yellow(frame, min_area=300):
    """
    Detect all yellow objects and return their centers.
    
    Args:
        frame: Input BGR image frame
        min_area: Minimum area to consider as valid object
        
    Returns:
        List of center coordinates [(x1, y1), (x2, y2), ...]
    """
    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Define yellow range
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([30, 255, 255])
    
    # Create mask
    mask = create_mask(hsv, lower_yellow, upper_yellow)
    
    return get_centers_from_mask(mask, min_area)


def visualize_all_detections(frame, red_centers, green_centers, blue_centers, yellow_centers):
    """
    Visualize all detected color centers on the frame.
    
    Args:
        frame: Input BGR image frame
        red_centers, green_centers, blue_centers, yellow_centers: Lists of center coordinates
        
    Returns:
        Frame with visualizations
    """
    output = frame.copy()
    
    detection_data = [
        ('red', red_centers, (0, 0, 255)),
        ('green', green_centers, (0, 255, 0)),
        ('blue', blue_centers, (255, 0, 0)),
        ('yellow', yellow_centers, (0, 255, 255))
    ]
    
    for color_name, centers, color_bgr in detection_data:
        for idx, center in enumerate(centers):
            # Draw filled circle at center
            cv2.circle(output, center, 8, color_bgr, -1)
            # Draw white outline
            cv2.circle(output, center, 12, (255, 255, 255), 2)
            # Add label with index
            text = f"{color_name}_{idx}"
            cv2.putText(output, text, (center[0] - 30, center[1] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return output


# Example usage
if __name__ == "__main__":
    # Option 1: Read from webcam
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect each color separately (returns list of centers)
        red_centers = detect_red(frame)
        green_centers = detect_green(frame)
        blue_centers = detect_blue(frame)
        yellow_centers = detect_yellow(frame)
        
        # Print results
        print("Detected centers:")
        print(f"  Red ({len(red_centers)} objects): {red_centers}")
        print(f"  Green ({len(green_centers)} objects): {green_centers}")
        print(f"  Blue ({len(blue_centers)} objects): {blue_centers}")
        print(f"  Yellow ({len(yellow_centers)} objects): {yellow_centers}")
        print("-" * 60)
        
        # Visualize
        output = visualize_all_detections(frame, red_centers, green_centers, 
                                         blue_centers, yellow_centers)
        cv2.imshow('Color Detection', output)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Option 2: Read from a single image
    # frame = cv2.imread('your_image.jpg')
    # red_centers = detect_red(frame)
    # green_centers = detect_green(frame)
    # blue_centers = detect_blue(frame)
    # yellow_centers = detect_yellow(frame)
    # 
    # print(f"Red: {red_centers}")
    # print(f"Green: {green_centers}")
    # print(f"Blue: {blue_centers}")
    # print(f"Yellow: {yellow_centers}")
    # 
    # output = visualize_all_detections(frame, red_centers, green_centers, 
    #                                  blue_centers, yellow_centers)
    # cv2.imshow('Result', output)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
