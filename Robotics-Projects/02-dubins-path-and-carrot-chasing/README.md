# Dubins Paths and Carrot-Chasing Path Following (MATLAB)

**Topic:** Plan a smooth, turn-radius-limited route through waypoints and make a vehicle follow it.

Plans a smooth, curvature-limited path through six waypoints using Dubins curves (minimum turn radius). Tabulates turn centres and entry/exit angles, then follows the path with the carrot-chasing guidance law in an animated simulation.

## Techniques

- Dubins path geometry
- Turn-radius / lateral-acceleration limits
- Carrot-chasing guidance

## Files

- `Carrot_Chasing.m`
- `Dubins_Path.m`
- `Dubins_Path_Table.m`
- `images/`: result figures

## Data

No dataset: waypoints and vehicle parameters are defined in the scripts.

## How to run

Run `Dubins_Path.m`, `Dubins_Path_Table.m` or `Carrot_Chasing.m` in MATLAB.

## Results

![Dubins_Path](images/Dubins_Path.png)
![Carrot-Chasing_Path](images/Carrot-Chasing_Path.png)
