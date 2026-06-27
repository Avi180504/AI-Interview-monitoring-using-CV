
## Overview

The **AI Interview Monitoring and  Gaze Tracking System** is a real-time computer vision application designed to monitor user eye movements and detect suspicious gaze deviations during exams, interviews, or secure assessments.

This system uses MediaPipe Face Mesh and OpenCV to track iris movement independently of head movement, making it suitable for malpractice detection scenarios where candidates may attempt to look away from the screen.

The system classifies gaze into:

* CENTER → User is focused on the screen
* LEFT / RIGHT / DOWN → Potential malpractice detected
* UP → Warning state

It provides:

* Real-time gaze monitoring
* Alert system with sound notification
* Warning and alert statistics
* Head-independent iris tracking



## Features

* Real-time iris detection using facial landmarks
* Head-independent gaze estimation
* Alert generation for suspicious eye movement
* Live webcam visualization
* Confidence scoring
* Distance-from-center measurement
* Calibration-based screen mapping
* Machine learning based gaze prediction using SVR



## Tech Stack

* Python
* OpenCV
* MediaPipe
* NumPy
* Pandas
* Scikit-learn
* **Joblib**



## How It Works

### 1. Webcam Initialization

The webcam captures live frames for analysis. 

Run:
python camera_test.py




### 2. Iris Detection

The system detects iris landmarks using MediaPipe Face Mesh and calculates iris centers. 

Run:
python iris_test.py



### 3. Calibration Data Collection

The user looks at predefined screen points while the system records iris positions. This data is stored for model training. 

Run:
python collect_data.py


### 4. Model Training

The collected data is used to train two Support Vector Regression (SVR) models:

* X-axis prediction
* Y-axis prediction

Run:
python train_model.py



### 5. Real-Time Monitoring

The main system tracks gaze and classifies whether the user is looking at the center or away. Suspicious movement triggers alerts. 

Run:
python gaze_predict.py




## Detection Logic

The system calculates:
Iris Position = Iris Center relative to Eye Socket Center


Then normalizes it:
Range: -1 to +1


Thresholds:

* **CENTER_THRESHOLD = 0.25**
* **ALERT_THRESHOLD = 0.5**

Logic:

| Distance from Center | Status  |
| -------------------- | ------- |
| < 0.25               | OK      |
| 0.25 – 0.5           | WARNING |
| > 0.5                | ALERT   |

---

## Alert Conditions

An alert is triggered when:

* Looking LEFT
* Looking RIGHT
* Looking DOWN
* multiple persons on screen 

The system plays a beep sound and increments the alert count.



## Use Cases

* Online proctoring
* Examination malpractice prevention
* Interview monitoring
* Attention tracking
* User behavior analysis



## Future Improvements


* Cheating pattern analytics
* Head pose estimation
* Eye closure detection
* Mobile deployment



## Limitations

* Requires proper lighting
* Performance depends on camera quality
* Accuracy varies based on calibration
* Works best for frontal face position


