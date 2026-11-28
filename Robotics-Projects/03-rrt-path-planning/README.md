# RRT Path Planning Around Polygon Obstacles (MATLAB)

**Topic:** Find a collision-free path through a map with polygon obstacles using a sampling-based planner.

Rapidly-exploring Random Tree planner on a 1000 × 1000 map with four polygon obstacles. Includes random sampling, nearest-node search, steering with a step size, collision checking and path back-tracking. Several runs and step-size settings are shown.

## Techniques

- RRT sampling-based planning
- Collision checking against polygons
- Parameter sensitivity (step size, node count)

## Files

- `RRT.m`
- `images/`: result figures

## Data

No dataset: the map and obstacles are defined in the script.

## How to run

Run `RRT.m` in MATLAB.

## Results

![RRT](images/RRT.png)
![RRT1](images/RRT1.png)
![RRT_ERROR](images/RRT_ERROR.png)
