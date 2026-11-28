% Step 1: Load input data
load('my_input.mat');
load('my_measurements.mat');

% Step 2: Initialize parameters
T = t(2) - t(1); % timestep
Q = diag([0.01, 0.25, 0.01]); % covariance matrix for process noise (3x3)
R = diag([0.01, 0.09, 0.09, 0.09, 0.09, 0.09]); % covariance matrix for measurement noise

% Step 3: Initialize state and covariance matrix
x = [0; 0; 0]; % initial state [x, y, theta]
P = diag([0, 0, 0]); % initial covariance matrix

% Step 4: UKF Algorithm
n = length(x);
alpha = 1e-3;
beta = 2;
kappa = 0;

lambda = alpha^2 * (n + kappa) - n;

for k = 2:length(t)
    % Prediction step
    u = [v(k-1); om(k-1)]; % input linear and angular velocities

    % Generate sigma points
    S = chol(P + Q, 'lower');
    sigma_points = [x, x + sqrt(n + lambda) * S, x - sqrt(n + lambda) * S];

    % Predict sigma points
    x_pred_points = zeros(size(sigma_points));
    for i = 1:2*n+1
        x_i = sigma_points(:, i);
        x_pred_i = x_i + T * [cos(x_i(3)), 0; sin(x_i(3)), 0; 0, 1] * u;
        x_pred_points(:, i) = x_pred_i;
    end

    % Compute predicted state and covariance
    x_pred = sum(x_pred_points, 2) / (2*n + 1);
    P_pred = ((x_pred_points - x_pred) * (x_pred_points - x_pred).' + Q) / (2*n + 1);

    % Measurement update step
    z = [r(k-1); b(k-1)]; % range and bearing measurements

    z_pred_points = zeros(2, 2*n+1);
    for i = 1:2*n+1
        x_i_pred = x_pred_points(:, i);
        dx = l(:, 1) - x_i_pred(1);
        dy = l(:, 2) - x_i_pred(2);
        r_pred = sqrt(dx.^2 + dy.^2);
        b_pred = atan2(dy, dx) - x_i_pred(3);
        z_pred_points(:, i) = [r_pred; b_pred];
    end

    % Calculate predicted measurement
    z_pred = sum(z_pred_points, 2) / (2*n + 1);

    % Compute measurement covariance and cross-covariance
    Pzz = zeros(2, 2);
    Pxz = zeros(n, 2);
    for i = 1:2*n+1
        z_i_pred = z_pred_points(:, i);
        Pzz = Pzz + ((z_i_pred - z_pred) * (z_i_pred - z_pred).' + R) / (2*n + 1);
        Pxz = Pxz + ((x_pred_points(:, i) - x_pred) * (z_i_pred - z_pred).' + Q) / (2*n + 1);
    end

    % Kalman gain
    K = Pxz / Pzz;

    % Update state and covariance
    x = x_pred + K * (z - z_pred);
    P = P_pred - K * Pzz * K.';

    % Normalize heading angle to [-pi, pi]
    x(3) = wrapToPi(x(3));

    % Store estimated pose
    estimated_pose(:, k) = x;
end

% Step 5: Plot results
figure;
plot(estimated_pose(1,:), estimated_pose(2,:), 'r');
hold on;
plot(v, om, 'b');
xlabel('x');
ylabel('y');
legend('Estimated Pose', 'True Pose');
grid on;

