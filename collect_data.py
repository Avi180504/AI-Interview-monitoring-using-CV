import cv2
import pandas as pd
from iris_utils import get_iris_center

# Screen resolution (virtual screen)
screen_w, screen_h = 1280, 720

# 9 calibration points in screen space
screen_points = [
    (0,0),(640,0),(1280,0),
    (0,360),(640,360),(1280,360),
    (0,720),(640,720),(1280,720)
]

cap = cv2.VideoCapture(0)
data = []

print("Look at the dot and press SPACE")

for i, sp in enumerate(screen_points):
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        h, w, _ = frame.shape

        # Convert screen point → camera frame point
        cam_x = int(sp[0] * w / screen_w)
        cam_y = int(sp[1] * h / screen_h)

        screen = frame.copy()
        cv2.circle(screen, (cam_x, cam_y), 10, (0,0,255), -1)
        cv2.putText(screen, f"Point {i+1}/9 - Press SPACE",
                    (30,50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("Calibration", screen)
        key = cv2.waitKey(1)

        if key == 32:
            print("Collecting samples...")
            for _ in range(25):
                ret, frame = cap.read()
                iris = get_iris_center(frame)
                if iris is not None:
                    left, right = iris
                    data.append([left[0], left[1], right[0], right[1], sp[0], sp[1]])
            break

cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(data, columns=["lx","ly","rx","ry","sx","sy"])
df.to_csv("calibration_data.csv", index=False)

print("Calibration complete")
print("Samples collected:", len(df))