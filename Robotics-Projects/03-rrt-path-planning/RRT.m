function RRT_Script
% Parameter initialization
x_max = 1000;
y_max = 1000;
poly = { [300,500; 200,200;450,300],[550,450;530,300;700,250;750,350],[600,700;650,500;750,600;800,780],[310,750;340,600;500,550;480,650]};
      
EPS = 100;
numNodes = 100;

% Initial points
q_start.coord = [0 0];
q_start.cost = 0 ;
q_start.parent = 0;

% Goal points
q_goal.coord = [600 600];
q_goal.cost = 0 ;
q_goal.parent = 0;
nodes(1) = q_start;

figure(1)
plotObstacles(poly);
axis([-5 x_max -5 y_max])
hold on
plot(q_start.coord(1), q_start.coord(2), 'ko', 'MarkerSize',10, 'MarkerFaceColor','k')
plot(q_goal.coord(1), q_goal.coord(2), 'go', 'MarkerSize',10, 'MarkerFaceColor','g')

for i = 1:numNodes
    q_rand = generateRandomPoint(x_max, y_max);

    [val, idx] = min(cellfun(@(x) norm(x.coord - q_rand), num2cell(nodes)));
    q_nearest = nodes(idx);
   
    q_new.coord = steer(q_nearest.coord, q_rand, EPS);
   
    % Check if new node is within any obstacle
    if ~checkCollision(q_new.coord, poly)
        q_new.cost =  q_nearest.cost + norm(q_nearest.coord - q_new.coord);
        q_new.parent =  idx;

        % Add new node to the list of nodes
        nodes = [nodes q_new];
        plot([q_nearest.coord(1), q_new.coord(1)], [q_nearest.coord(2), q_new.coord(2)], 'r', 'LineWidth', 2);
    end

    if norm(nodes(end).coord - q_goal.coord) <= EPS
        break;
    end
end

D = arrayfun(@(n) norm(n.coord - q_goal.coord), nodes);
[val, idx] = min(D);
q_final = nodes(idx);
q_goal.parent = idx;
nodes = [nodes q_goal];
[~, pathIndices] = connectPathNodes(nodes, q_goal);

for i = 1:(length(pathIndices)-1)
    n1 = nodes(pathIndices(i));
    n2 = nodes(pathIndices(i+1));
    plot([n1.coord(1), n2.coord(1)], [n1.coord(2), n2.coord(2)], 'm', 'LineWidth', 2);
end
hold off

    function q_rand = generateRandomPoint(x_max, y_max)
        q_rand = [floor(rand(1) * x_max) floor(rand(1) * y_max)];
    end

    function q_new = steer(q_nearest, q_rand, EPS)
        if norm(q_nearest - q_rand) > EPS
            vec = q_rand - q_nearest;
            q_new = q_nearest + (vec / norm(vec)) * EPS;
        else
            q_new = q_rand;
        end
    end

    function plotObstacles(poly)
        for i = 1:length(poly)
            fill(poly{i}(:,1), poly{i}(:,2), 'k');
            hold on
        end
    end

    function [q_end, pathIndices] = connectPathNodes(nodes, q_end)
        pathIndices = [];
        while q_end.parent ~= 0
            pathIndices = [q_end.parent, pathIndices];
            q_end = nodes(q_end.parent);
        end
        pathIndices = [pathIndices, length(nodes)];
    end
   
    function collision = checkCollision(point, poly)
        collision = any(cellfun(@(p) inpolygon(point(1), point(2), p(:,1), p(:,2)), poly));
    end
end