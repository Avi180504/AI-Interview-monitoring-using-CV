import cv2
from iris_utils import get_iris_center

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    iris = get_iris_center(frame)

    if iris is not None:
        left, right = iris
        cv2.circle(frame, (int(left[0]), int(left[1])), 5, (0,255,0), -1)
        cv2.circle(frame, (int(right[0]), int(right[1])), 5, (0,255,0), -1)
        print("Iris detected")

    cv2.imshow("Iris Test", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()