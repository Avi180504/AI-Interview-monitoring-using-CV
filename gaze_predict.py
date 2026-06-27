import cv2
import mediapipe as mp
import numpy as np
import winsound
import time

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Iris and face keypoint indices
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE = [33, 133]  # Left eye corners (inner and outer)
RIGHT_EYE = [362, 263]  # Right eye corners (inner and outer)
LEFT_EYE_UPPER = [159]
LEFT_EYE_LOWER = [145]
RIGHT_EYE_UPPER = [386]
RIGHT_EYE_LOWER = [374]

# Thresholds for gaze detection (stricter for malpractice system)
CENTER_THRESHOLD = 0.25  # Iris must be within 25% of eye center to count as CENTER
ALERT_THRESHOLD = 0.5  # Alert if iris moves beyond 50% from center

last_alert_time = 0
alert_cooldown = 0.5  # Minimum seconds between alerts

def get_iris_gaze(frame, landmarks):
    """
    Calculate ONLY iris position relative to eye socket (head-independent).
    Returns: direction, confidence, iris_x_normalized, iris_y_normalized
    """
    h, w, _ = frame.shape
    
    # Get iris centers (averaged from 4 points)
    left_iris_points = [landmarks[i] for i in LEFT_IRIS]
    right_iris_points = [landmarks[i] for i in RIGHT_IRIS]
    
    left_iris = np.array([[p.x * w, p.y * h] for p in left_iris_points]).mean(axis=0)
    right_iris = np.array([[p.x * w, p.y * h] for p in right_iris_points]).mean(axis=0)
    
    # Get eye socket boundaries (FIXED - not affected by head rotation)
    left_eye_left = landmarks[LEFT_EYE[0]]
    left_eye_right = landmarks[LEFT_EYE[1]]
    right_eye_left = landmarks[RIGHT_EYE[0]]
    right_eye_right = landmarks[RIGHT_EYE[1]]
    
    # Get eye upper and lower for height calculation
    left_eye_upper = landmarks[LEFT_EYE_UPPER[0]]
    left_eye_lower = landmarks[LEFT_EYE_LOWER[0]]
    right_eye_upper = landmarks[RIGHT_EYE_UPPER[0]]
    right_eye_lower = landmarks[RIGHT_EYE_LOWER[0]]
    
    left_eye_left_px = np.array([left_eye_left.x * w, left_eye_left.y * h])
    left_eye_right_px = np.array([left_eye_right.x * w, left_eye_right.y * h])
    left_eye_upper_px = np.array([left_eye_upper.x * w, left_eye_upper.y * h])
    left_eye_lower_px = np.array([left_eye_lower.x * w, left_eye_lower.y * h])
    right_eye_left_px = np.array([right_eye_left.x * w, right_eye_left.y * h])
    right_eye_right_px = np.array([right_eye_right.x * w, right_eye_right.y * h])
    right_eye_upper_px = np.array([right_eye_upper.x * w, right_eye_upper.y * h])
    right_eye_lower_px = np.array([right_eye_lower.x * w, right_eye_lower.y * h])
    
    # Calculate normalized iris position within eye socket (-1 to +1 range, 0 = center)
    # More sensitive calculation
    left_eye_width = left_eye_right_px[0] - left_eye_left_px[0]
    left_eye_center_x = left_eye_left_px[0] + left_eye_width / 2
    left_iris_x_norm = (left_iris[0] - left_eye_center_x) / (left_eye_width / 2 + 1) if left_eye_width > 5 else 0
    
    right_eye_width = right_eye_right_px[0] - right_eye_left_px[0]
    right_eye_center_x = right_eye_left_px[0] + right_eye_width / 2
    right_iris_x_norm = (right_iris[0] - right_eye_center_x) / (right_eye_width / 2 + 1) if right_eye_width > 5 else 0
    
    # Clamp values to -1 to +1
    left_iris_x_norm = np.clip(left_iris_x_norm, -1, 1)
    right_iris_x_norm = np.clip(right_iris_x_norm, -1, 1)
    
    # Average horizontal position from both eyes
    iris_x_norm = (left_iris_x_norm + right_iris_x_norm) / 2
    
    # Calculate vertical position with better precision
    left_eye_center_y = (left_eye_upper_px[1] + left_eye_lower_px[1]) / 2
    left_eye_height = abs(left_eye_upper_px[1] - left_eye_lower_px[1])
    left_iris_y_norm = (left_iris[1] - left_eye_center_y) / (left_eye_height / 2) if left_eye_height > 0 else 0
    
    right_eye_center_y = (right_eye_upper_px[1] + right_eye_lower_px[1]) / 2
    right_eye_height = abs(right_eye_upper_px[1] - right_eye_lower_px[1])
    right_iris_y_norm = (right_iris[1] - right_eye_center_y) / (right_eye_height / 2) if right_eye_height > 0 else 0
    
    # Average vertical position
    iris_y_norm = (left_iris_y_norm + right_iris_y_norm) / 2
    iris_y_norm = np.clip(iris_y_norm, -1, 1)
    
    # Calculate distance from center (Euclidean distance)
    # Use absolute values for better center detection
    distance_from_center = np.sqrt(iris_x_norm**2 + iris_y_norm**2)
    
    # Determine gaze status with adjusted thresholds
    if distance_from_center < CENTER_THRESHOLD:
        direction = "CENTER"
        status = "OK"
        confidence = 1.0 - distance_from_center
        color = (0, 255, 0)  # Green
    elif distance_from_center < ALERT_THRESHOLD:
        # Determine which direction
        if abs(iris_x_norm) > abs(iris_y_norm):
            direction = "LEFT" if iris_x_norm < 0 else "RIGHT"
        else:
            direction = "UP" if iris_y_norm < 0 else "DOWN"
        status = "WARNING"
        confidence = distance_from_center
        color = (0, 165, 255)  # Orange
    else:
        # Far from center - determine direction and status
        if abs(iris_x_norm) > abs(iris_y_norm):
            direction = "LEFT" if iris_x_norm < 0 else "RIGHT"
        else:
            direction = "UP" if iris_y_norm < 0 else "DOWN"
        
        # Only alert for LEFT, RIGHT, DOWN
        if direction in ["LEFT", "RIGHT", "DOWN"]:
            status = "ALERT"
            color = (0, 0, 255)  # Red
        else:
            status = "WARNING"  # UP is warning, not alert
            color = (0, 165, 255)  # Orange
        
        confidence = min(distance_from_center, 1.0)
    
    return direction, status, confidence, iris_x_norm, iris_y_norm, left_iris, right_iris, color, distance_from_center

cap = cv2.VideoCapture(0)

print("=" * 60)
print("MALPRACTICE MONITORING SYSTEM")
print("=" * 60)
print("This system tracks iris position ONLY (head-independent)")
print("ALERT generated if user looks away from center")
print("Press ESC to exit")
print("=" * 60)

frame_count = 0
alert_count = 0
warning_count = 0
start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    
    frame_count += 1
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    
    # Use camera feed as background
    display = frame.copy()
    
    # Darken background slightly for text visibility
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (w, 250), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.3, display, 0.7, 0, display)
    
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        
        # Get iris-only gaze (head-independent)
        direction, status, confidence, iris_x, iris_y, left_iris, right_iris, color, distance_from_center = get_iris_gaze(frame, landmarks)
        
        # Draw eye boundaries for reference
        left_eye_left = landmarks[LEFT_EYE[0]]
        left_eye_right = landmarks[LEFT_EYE[1]]
        right_eye_left = landmarks[RIGHT_EYE[0]]
        right_eye_right = landmarks[RIGHT_EYE[1]]
        
        h, w, _ = frame.shape
        left_eye_L = (int(left_eye_left.x * w), int(left_eye_left.y * h))
        left_eye_R = (int(left_eye_right.x * w), int(left_eye_right.y * h))
        right_eye_L = (int(right_eye_left.x * w), int(right_eye_left.y * h))
        right_eye_R = (int(right_eye_right.x * w), int(right_eye_right.y * h))
        
        # Draw eye socket boundaries
        # cv2.line(display, left_eye_L, left_eye_R, (200, 200, 100), 2)
        # cv2.line(display, right_eye_L, right_eye_R, (200, 200, 100), 2)
        
        # Draw iris circles on display
        # cv2.circle(display, tuple(map(int, left_iris)), 8, (0, 255, 0), -1)
        # cv2.circle(display, tuple(map(int, right_iris)), 8, (0, 255, 0), -1)
        # cv2.circle(display, tuple(map(int, left_iris)), 10, (0, 255, 0), 2)
        # cv2.circle(display, tuple(map(int, right_iris)), 10, (0, 255, 0), 2)
        # Draw crosshairs for iris tracking precision
        # for iris_pos in [left_iris, right_iris]:
        #     x, y = int(iris_pos[0]), int(iris_pos[1])
        #     cv2.line(display, (x - 15, y), (x + 15, y), (0, 255, 0), 2)
        #     cv2.line(display, (x, y - 15), (x, y + 15), (0, 255, 0), 2)
        #     cv2.circle(display, (x, y), 3, (255, 255, 0), -1)
        
        # Main status display
        status_text = f"STATUS: {status}"
        status_color = color
        
        if status == "OK":
            cv2.putText(display, status_text, (30, 80),
                        cv2.FONT_HERSHEY_DUPLEX, 2, status_color, 3)
            cv2.putText(display, "LOOKING AT CENTER", (30, 140),
                        cv2.FONT_HERSHEY_DUPLEX, 1.8, status_color, 2)
        elif status == "WARNING":
            cv2.putText(display, status_text, (30, 80),
                        cv2.FONT_HERSHEY_DUPLEX, 2, status_color, 3)
            cv2.putText(display, f"Looking: {direction}", (30, 140),
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, status_color, 2)
            warning_count += 1
        else:  # ALERT
            cv2.putText(display, status_text, (30, 80),
                        cv2.FONT_HERSHEY_DUPLEX, 2, status_color, 3)
            cv2.putText(display, f"EYES AWAY: {direction}", (30, 140),
                        cv2.FONT_HERSHEY_DUPLEX, 1.8, status_color, 3)
            
            # Trigger alert
            current_time = time.time()
            if current_time - last_alert_time > alert_cooldown:
                winsound.Beep(1000, 300)  # 1000Hz beep for 300ms
                last_alert_time = current_time
                alert_count += 1
        
        # Iris position values
        cv2.putText(display, f"Iris X: {iris_x:+.2f}  Y: {iris_y:+.2f}", (30, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 0), 2)
        
        # Confidence and Distance from center
        cv2.putText(display, f"Confidence: {confidence:.2f} | Distance: {distance_from_center:.2f}", (30, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)
        
        # Statistics at bottom
        elapsed = time.time() - start_time
        cv2.putText(display, f"Alerts: {alert_count} | Warnings: {warning_count} | Time: {elapsed:.0f}s", 
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 100, 100), 2)
    
    else:
        cv2.putText(display, "No face detected - Please face camera", (30, 100),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 2)
    
    cv2.imshow("MALPRACTICE MONITORING - Iris Tracking Only (Head-Independent)", display)
    
    if cv2.waitKey(1) == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 60)
print("MONITORING SESSION ENDED")
print("=" * 60)
print(f"Total Alerts: {alert_count}")
print(f"Total Warnings: {warning_count}")
print(f"Session Duration: {time.time() - start_time:.1f} seconds")
print("=" * 60)

