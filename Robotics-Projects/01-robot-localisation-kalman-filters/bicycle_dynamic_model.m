function xk = bicycle_dynamic_model(uk, xk_minus_1, wk_minus_1, T)
    % Inputs:
    % uk - input vector [v; omega] (linear and angular velocity)
    % xk_minus_1 - previous state vector [x; y; theta] (position and heading)
    % wk_minus_1 - process noise vector [w_x; w_y; w_theta]
    % T - timestep

    % Unpack the inputs
    v = uk(1); % linear velocity
    omega = uk(2); % angular velocity

    % Calculate the state transition matrix Fk
    Fk = eye(3) + T * [0, 0, -v * sin(xk_minus_1(3));
                       0, 0, v * cos(xk_minus_1(3));
                       0, 0, 0];
   
    % Calculate the process noise covariance matrix Qk
    Qk = [0, 0, 0;
          0, 0, 0;
          0, 0, T^2 * norm(wk_minus_1)^2];

    % Update the state estimate
    xk = xk_minus_1 + T * [v * cos(xk_minus_1(3));
                           v * sin(xk_minus_1(3));
                           omega] + wk_minus_1;

    % Normalize heading angle (between -pi and pi)
    xk(3) = wrapToPi(xk(3));
end



% Initialize variables
N = length(t); % number of timesteps
x_est = zeros(3, N); % estimated state vector
cov_est = zeros(3, 3, N); % estimated covariance matrix

% Set initial state estimate and covariance
x_est(:, 1) = x0;
cov_est(:, :, 1) = diag([0.01, 0.25, 2]);

% Prediction step
for k = 2:N
    % Calculate the predicted state and covariance
    x_pred = bicycle_dynamic_model([v(k); om(k)], x_est(:, k-1), [0; 0; 0], t(k) - t(k-1));
    Fk = calculate_Fk([v(k); om(k)], x_est(:, k-1), t(k) - t(k-1)); % You need to implement this function to calculate the state transition matrix Fk
    Qk = calculate_Qk([v(k); om(k)], x_est(:, k-1), t(k) - t(k-1)); % You need to implement this function to calculate the process noise covariance matrix Qk
    cov_pred = Fk * cov_est(:, :, k-1) * Fk' + Qk;

    % Update the state and covariance estimates
    x_est(:, k) = x_pred;
    cov_est(:, :, k) = cov_pred;
end