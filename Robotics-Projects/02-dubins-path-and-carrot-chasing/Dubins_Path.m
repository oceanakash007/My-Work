clc;
clear;
close all;

% Waypoints and desired heading angles
waypoints = [0 10; 60 60; 80 120; 150 70; 100 30; 50 0];
heading_angles = [0; 45; 30; -90; -120; -180];

% Turn radius and step size
radius = 5;
step_size = 0.1;

% Initialize variables
path = [];
exit_angles = [];
entry_angles = [];
exit_locations = [];
entry_locations = [];

% Generate Dubins path for each waypoint
for i = 2:length(waypoints)
    % Get current and previous waypoints
    previous_waypoint = waypoints(i-1, :);
    current_waypoint = waypoints(i, :);
   
    % Get current and previous desired heading angles
    previous_heading_angle = deg2rad(heading_angles(i-1));
    current_heading_angle = deg2rad(heading_angles(i));
   
    % Calculate circle centers
    circle_center_1 = previous_waypoint + radius*[cos(previous_heading_angle), sin(previous_heading_angle)];
    circle_center_2 = current_waypoint - radius*[cos(current_heading_angle), sin(current_heading_angle)];
   
    % Calculate entry and exit angles
    entry_angle = wrapTo360(radtodeg(atan2(circle_center_2(2)-previous_waypoint(2), circle_center_2(1)-previous_waypoint(1))));
    exit_angle = wrapTo360(radtodeg(atan2(current_waypoint(2)-circle_center_1(2), current_waypoint(1)-circle_center_1(1))));
   
    % Calculate entry and exit locations
    entry_location = previous_waypoint + radius*[cosd(entry_angle), sind(entry_angle)];
    exit_location = current_waypoint - radius*[cosd(exit_angle), sind(exit_angle)];
   
    % Generate circular path segment
    theta = deg2rad(entry_angle):step_size:deg2rad(exit_angle);
    circular_path_x = circle_center_1(1) + radius*cos(theta);
    circular_path_y = circle_center_1(2) + radius*sin(theta);
   
    % Add circular path segment to overall path
    path = [path; circular_path_x', circular_path_y'];
   
    % Store values for current waypoint
    exit_angles = [exit_angles; exit_angle];
    entry_angles = [entry_angles; entry_angle];
    exit_locations = [exit_locations; exit_location];
    entry_locations = [entry_locations; entry_location];
end

% Display the Dubins path
figure;
plot(waypoints(:,1), waypoints(:,2), 'ro-');
hold on;
plot(path(:,1), path(:,2), 'b');
xlabel('X');
ylabel('Y');
title('Dubins Path');
legend('Waypoints', 'Dubins Path');

% Display the generated table
table_data = table(waypoints(2:end,:), circle_centers, exit_angles, entry_angles, exit_locations, entry_locations, ...
    'VariableNames', {'Waypoints', 'Circle Centers', 'Exit Angles (degrees)', 'Entry Angles (degrees)', 'Exit Locations', 'Entry Locations'});
disp(table_data);
