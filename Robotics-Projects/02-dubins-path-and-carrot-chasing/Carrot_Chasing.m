% Carrot-Chasing Path Following Algorithm with Visual Animation

% Define waypoints
waypoints = [0 10; 60 60; 80 120; 150 70; 100 30; 50 0];

% Define initial position and heading angle
initialPos = [0 0];
initialHeading = 0;

% Define desired velocity
velocity = 5; % m/s

% Define carrot distance
carrotDist = 5; % m

% Initialize current position and heading angle
currentPos = initialPos;
currentHeading = initialHeading;

% Initialize current waypoint index
waypointIndex = 1;

% Create a figure for animation
figure('Renderer', 'OpenGL');
axis equal;
xlabel('X-coordinate');
ylabel('Y-coordinate');
title('Carrot-Chasing Path Following Algorithm');
hold on;

% Add waypoints to the plot
plot(waypoints(:, 1), waypoints(:, 2), 'bx', 'LineWidth', 2);
legend('Waypoints', 'Location', 'Best');

% Create empty arrays for holding the path and the current position
path = [];
currentPathPos = plot([], [], 'ro', 'MarkerSize', 6, 'MarkerFaceColor', 'r');

% Loop until all waypoints are reached
while waypointIndex <= size(waypoints, 1)
    % Get current waypoint
    currentWaypoint = waypoints(waypointIndex, :);
   
    % Calculate the distance to the current waypoint
    distanceToWaypoint = norm(currentWaypoint - currentPos);
   
    % If the distance is less than the carrot distance, move to next waypoint
    if distanceToWaypoint < carrotDist
        waypointIndex = waypointIndex + 1;
        continue;
    end
   
    % Calculate the vector from the current position to the current waypoint
    desiredVector = currentWaypoint - currentPos;
   
    % Calculate the direction angle of the desired vector
    desiredHeading = atan2(desiredVector(2), desiredVector(1));
   
    % Calculate the error angle between the desired heading and current heading
    errorAngle = desiredHeading - currentHeading;
   
    % Wrap the error angle between -pi and pi
    errorAngle = mod(errorAngle + pi, 2*pi) - pi;
   
    % Update the current heading based on the error angle and desired velocity
    currentHeading = currentHeading + errorAngle;
   
    % Update the current position based on the current heading and desired velocity
    currentPos(1) = currentPos(1) + velocity * cos(currentHeading);
    currentPos(2) = currentPos(2) + velocity * sin(currentHeading);
   
    % Add the current position to the path
    path = [path; currentPos];
   
    % Update the position of the current path point in the animation
    set(currentPathPos, 'XData', path(:, 1), 'YData', path(:, 2));
   
    % Plot the current position and waypoint
    plot(currentPos(1), currentPos(2), 'ro', 'MarkerSize', 6, 'MarkerFaceColor', 'r');
    drawnow;
end

% Plot the final path
plot(path(:, 1), path(:, 2), 'g-', 'LineWidth', 2);
legend('Waypoints', 'Path', 'Location', 'Best');
hold off;
