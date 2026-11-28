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

% Step 4: EKF Algorithm
for k = 2:length(t)
    % Prediction step
    u = [v(k-1); om(k-1)]; % input linear and angular velocities
    x_pred = x + T * [cos(x(3)), 0; sin(x(3)), 0; 0, 1] * u;
    F = eye(3) + T * [0, 0, -v(k-1)*sin(x(3)); 0, 0, v(k-1)*cos(x(3)); 0, 0, 0];
    P_pred = F * P * F' + Q;

    % Measurement update step
    z = [r(k-1); b(k-1)]; % range and bearing measurements
    for j = 1:length(l)
        xl = l(j, 1); % x-coordinate of landmark j
        yl = l(j, 2); % y-coordinate of landmark j
       
        % LIDAR measurement using range and bearing
        dx = xl - x_pred(1);
        dy = yl - x_pred(2);
        r_pred = sqrt(dx^2 + dy^2);
        b_pred = atan2(dy, dx) - x_pred(3);
        if b_pred < -pi
            b_pred = b_pred + 2*pi;
        elseif b_pred > pi
            b_pred = b_pred - 2*pi;
        end
        z_pred = [r_pred; b_pred];

        % Update current state and covariance matrix
        H = [-(dx/r_pred), -(dy/r_pred), 0; dy/(r_pred^2), -dx/(r_pred^2), -1];
        S = H * P_pred * H' + R;
        K = P_pred * H' / S;
        x_pred(3) = wrapToPi(x_pred(3)); % Normalize heading angle to [-pi, pi]
        x = x_pred + K * (z - z_pred);
        P = (eye(3) - K * H) * P_pred;
       
        % Store estimated pose
        estimated_pose(:, k) = x;
    end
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
