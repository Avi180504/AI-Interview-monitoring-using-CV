# Gaze Tracking Calibration Guide

## Steps to properly calibrate your gaze tracking system:

### 1. Collect Calibration Data
```bash
python collect_data.py
```

**What to do:**
- Position yourself in front of your camera
- The program will show a red dot moving to 9 different positions
- For EACH position:
  1. **Look directly at the red dot**
  2. **Press SPACE to collect 25 iris tracking samples**
  3. Wait for it to move to the next position
- Total: 9 points × 25 samples = 225 samples

### 2. Train the Model
```bash
python train_model.py
```

**Expected output:**
```
Training samples: 225
Fitting model_x...
Fitting model_y...
Saving models...
Model trained successfully.
```

This trains two SVR models:
- `model_x.pkl` - predicts horizontal gaze position
- `model_y.pkl` - predicts vertical gaze position

### 3. Run Gaze Tracking
```bash
python gaze_predict.py
```

**What you'll see:**
- Webcam feed with a green dot showing predicted gaze
- Text label showing: "Looking Left/Right/Center/Down"
- Press ESC to exit

## Troubleshooting

**Issue: train_model.py shows no output**
- Use unbuffered mode: `python -u train_model.py`

**Issue: Always showing "Looking Center"**
- Your calibration data has wrong screen coordinates
- Re-run the calibration process (see Step 1 above)
- Make sure you PRESS SPACE for each of the 9 points

**Issue: Model not found**
- Run `train_model.py` after collecting data
