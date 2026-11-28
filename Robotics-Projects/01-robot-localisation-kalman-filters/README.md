# Mobile Robot Localisation with Kalman Filters (MATLAB)

**Topic:** Estimate a mobile robot's position and heading from noisy odometry and landmark measurements.

Estimates the pose (x, y, θ) of a mobile robot from odometry inputs and range/bearing measurements. Implements an Extended Kalman Filter, an Unscented Kalman Filter, an EKF variant with a lidar offset, and a bicycle-model localisation with its dynamic model.

## Techniques

- EKF
- UKF (sigma points)
- Bicycle / unicycle motion models
- Process and measurement noise tuning

## Files

- `BicycleRobotLocalization.m`
- `bicycle_dynamic_model.m`
- `ekf.m`
- `ekf_lidar.m`
- `ukf.m`
- `images/`: result figures

## Data

Simulated robot input and measurement logs (`my_input.mat`, `my_measurements.mat`) are not included. Any time-stamped velocity-input and landmark-measurement log in the same format will work.

## How to run

Put the two `.mat` files in the folder and run `ekf.m`, `ukf.m` or `ekf_lidar.m` in MATLAB.

## Results

![EKF](images/EKF.png)
