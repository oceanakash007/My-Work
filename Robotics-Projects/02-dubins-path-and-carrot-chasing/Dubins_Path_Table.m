
% Define waypoints
waypoints = [0 10; 60 60; 80 120; 150 70; 100 30; 50 0];

% Define turn radius and maximum lateral acceleration
radius = 5; % m
maxAcceleration = 5; % m/s^2

% Initialize table variables
circleCenters = zeros(size(waypoints, 1)-1, 2);
exitAngles = zeros(size(waypoints, 1)-1, 1);
entryAngles = zeros(size(waypoints, 1)-1, 1);
exitLocations = zeros(size(waypoints, 1)-1, 2);
entryLocations = zeros(size(waypoints, 1)-1, 2);

% Calculate Dubins path segments for each pair of waypoints
for i = 1:size(waypoints, 1)-1
    startPoint = waypoints(i, :);
    endPoint = waypoints(i+1, :);
   
    % Calculate circle centers
    midPoint = (startPoint + endPoint) / 2;
    directionVector = (endPoint - startPoint) / norm(endPoint - startPoint);
    perpendicularVector = [-directionVector(2), directionVector(1)];
    circleCenter1 = midPoint + radius * perpendicularVector;
    circleCenter2 = midPoint - radius * perpendicularVector;
    circleCenters(i, :) = circleCenter1;
   
    % Calculate entry and exit angles
    entryAngle = atan2(startPoint(2) - circleCenter1(2), startPoint(1) - circleCenter1(1));
    exitAngle = atan2(endPoint(2) - circleCenter2(2), endPoint(1) - circleCenter2(1));
    entryAngles(i) = entryAngle * 180/pi;
    exitAngles(i) = exitAngle * 180/pi;
   
    % Calculate entry and exit locations
    exitLocation = circleCenter2 + radius * [cos(exitAngle), sin(exitAngle)];
    entryLocation = circleCenter1 + radius * [cos(entryAngle), sin(entryAngle)];
    exitLocations(i, :) = exitLocation;
    entryLocations(i, :) = entryLocation;
end

% Display the table
waypointTable = table(waypoints(2:end, :), circleCenters, exitAngles, entryAngles, exitLocations, entryLocations, 'VariableNames', {'Waypoints', 'CircleCenters', 'ExitAngles', 'EntryAngles', 'ExitLocations', 'EntryLocations'});
disp(waypointTable);