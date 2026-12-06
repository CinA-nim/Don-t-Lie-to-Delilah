# Don't Lie to Delilah — V2

## Project Overview

Delilah is an emotional support robot that retrieves objects based on a user's emotional state. The system uses a LeKiwi robot equipped with a five-degree-of-freedom robotic arm and a separate gripper actuator.

## Arm Control

The arm control system implements:

- Homogeneous transformation matrices
- Product of Exponentials forward kinematics
- Analytical and numerical Jacobians
- Numerical inverse kinematics
- Workspace analysis
- Quintic joint-space trajectory generation
- Gripper control
- Preliminary collision checking
- Autonomous pick-and-place planning

## Target Objects

| Emotion | Object |
|---|---|
| Happy | Sunflower |
| Sad | Tissues |
| Angry | Reese's chocolate |
| Bored | Dinosaur plushie |

## Simulation

The project uses the FOR26 LeKiwi MuJoCo simulator. The mobile base remains stationary while the arm retrieves an object and delivers it to a designated tray.

## Environment

- Ubuntu 24.04
- Python 3.12
- Conda environment: ros_mujoco
- MuJoCo
- ROS 2 Jazzy for future integration

## Development Status

The initial simulation implementation requires kinematic calibration, grasp validation, collision checking improvements, and randomized pick-and-place testing before deployment on the physical robot.

## Reference

NYU Foundations of Robotics, FOR26 repository:

https://github.com/lair-research-nyu/FOR26