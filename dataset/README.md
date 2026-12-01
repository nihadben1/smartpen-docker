# Dataset (not included)

The handwriting dataset is private and is not published in this repository.

The pipeline expects this layout (created automatically by `flask-dashboard`):

```
dataset/
├── dysgraphia/   # one CSV per recording
├── normal/
├── temp/
└── index.csv
```

Each CSV contains six-axis IMU samples from the MPU-6050: `ax, ay, az, gx, gy, gz`.
