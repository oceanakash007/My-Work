function BicycleRobotLocalization
    % Load data
       data = load('my_input.mat');
    measurements = load('my_measurements.mat');

 % Define variables
    x_est = zeros(3, length(data.t));  % State vector
    x_est(:, 1) = [0; 0; 0]; % Robot initial pose
    P_est = zeros(3, 3, length(data.t)); % State covariance matrices
    P_est(:,:, 1) = diag([1 1 0.5]); % Initial covariance matrix

    Q = diag([0.01 0.25 0.25]); % Process noise covariance matrix
    R = diag([0.01 0.01 0.09,0.09,0.25]); % Measurement noise covariance matrix
    % Initialize state and covariance matrices
    xPred = x_est(:, 1);
    PPred = P_est(:, :, 1);

    for t = 2:length(data.t)
        dt = data.t(t) - data.t(t-1); % Time step

        % Predict step
        [xPred, PPred] = predictStep(xPred, PPred, data.v(t-1), data.om(t-1), dt, Q);

        % Correct step
        for i = 1:size(measurements.l, 1)
            z = [measurements.r(i, t); measurements.b(i, t)]; % Current measurement
            [xPred, PPred] = correctStep(xPred, PPred, z, measurements.l(i, :), Q);
        end

        % Store results
        x_est(:, t) = xPred;
        P_est(:, :, t) = PPred;
    end

    plotResults(data.t, data.v, data.om, x_est, P_est);
end

function [xPred, PPred] = predictStep(x, P, v, om, dt, Q)
    % Load necessary toolboxes
    addpath('toolbox\');
   
    % Define prediction function
    f = @(x, v, om, dt)(x + dt * [v * cos(x(3) + om); v * sin(x(3) + om); om]);

    % Perform prediction step
    xPred = f(x, v, om, dt);
    jF = numerical_jacobian(f, x, v, om, dt);
    PPred = jF * P * jF' + Q;
end

function [xPred, PPred] = correctStep(x, P, z, l, Q)
    % Load necessary toolboxes
    addpath('toolbox\');

    % Define measurement function
    h = @(x, l) sqrt(sum((l - x(1:2)').^2));

    % Update
    for i = 1:length(z)
        jH = numerical_jacobian(h, x, l);
        K = P * jH' / (jH * P * jH' + Q);
        x = x + K * (z(i) - h(x));
        P = (eye(3) - K * jH) * P;
    end

    xPred = x;
    PPred = P;
end

function plotResults(t, v, om, x_est, P_est)
    figure;
    error_ellipse(P_est(1:2, 1:2, end), x_est(1:2, end));
    hold on;
    plot(x_est(1, :), x_est(2, :));
    xlabel('x [m]');
    ylabel('y [m]');
    title('Estimated trajectory');
end

function jH = numerical_jacobian(f, x, v, om, dt)
    % Calculate numerical jacobian
    jH = zeros(1, length(x));
    delta = 1e-12;
    fx = f(x, v, om, dt);
    for i = 1:length(x)
        x_prime = x;
        x_prime(i) = x_prime(i) + delta;
        fx_prime = f(x_prime, v, om, dt);
        jH(i) = (fx_prime - fx) / delta;
    end
end
