import cv2
import numpy as np


def get_blocks_angles_and_centers_color(image, lower_hsv, upper_hsv, min_area=100):
    """
    Detect blocks of a specific color using HSV thresholding.
    Returns list of dicts with 'center', 'angle', and 'rect' for each detected block.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # Clean up mask with morphological operations
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        rect = cv2.minAreaRect(cnt)
        center = tuple(map(int, rect[0]))
        angle = rect[-1]
        if angle < -45:
            angle = 90 + angle
        result.append({'center': center, 'angle': angle, 'rect': rect})
    return result


def draw_blocks_with_angles(frame, blocks_info_list):
    """
    Draw bounding boxes and angle labels on frame for multiple colors.
    blocks_info_list is a list of tuples: (blocks_info, box_color, text_color)
    """
    output = frame.copy()
    for blocks_info, box_color, text_color in blocks_info_list:
        for block in blocks_info:
            rect = block['rect']
            box_points = cv2.boxPoints(rect)
            box_points = np.int0(box_points)
            cv2.drawContours(output, [box_points], 0, box_color, 2)
            center = block['center']
            angle = block['angle']
            text = f"Angle: {angle:.1f} deg"
            cv2.putText(output, text, (center[0] - 40, center[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
            cv2.circle(output, center, 5, (255, 0, 0), -1)  # Blue center dot
    return output


def main():
    # HSV color ranges for red (two ranges due to hue wrap), green, blue, yellow
    lower_red1 = np.array([0, 100, 100])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 100, 100])
    upper_red2 = np.array([179, 255, 255])

    lower_green = np.array([40, 50, 50])
    upper_green = np.array([80, 255, 255])

    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([130, 255, 255])

    lower_yellow = np.array([15, 100, 100])
    upper_yellow = np.array([40, 255, 255])

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open camera.")
        return

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect red blocks by combining two masks
        blocks_red1 = get_blocks_angles_and_centers_color(frame, lower_red1, upper_red1)
        blocks_red2 = get_blocks_angles_and_centers_color(frame, lower_red2, upper_red2)
        blocks_red = blocks_red1 + blocks_red2

        blocks_green = get_blocks_angles_and_centers_color(frame, lower_green, upper_green)
        blocks_blue = get_blocks_angles_and_centers_color(frame, lower_blue, upper_blue)
        blocks_yellow = get_blocks_angles_and_centers_color(frame, lower_yellow, upper_yellow)

        # Prepare all blocks info with colors for drawing (BGR)
        blocks_info_list = [
            (blocks_red, (0, 0, 255), (255, 255, 255)),     # Red box, white text
            (blocks_green, (0, 255, 0), (0, 0, 0)),          # Green box, black text
            (blocks_blue, (255, 0, 0), (255, 255, 255)),     # Blue box, white text
            (blocks_yellow, (0, 255, 255), (0, 0, 0))        # Yellow box, black text
        ]

        output = draw_blocks_with_angles(frame, blocks_info_list)

        cv2.imshow("All Color Block Detection and Angles", output)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
