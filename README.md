# Physical AI: Perception, Navigation, and Manipulation Framework

This repository integrates three core components of robotics: scene perception through 3D reconstruction, autonomous navigation in simulated environments, and robotic manipulation using kinematics and deep learning.

## Module 1: Scene Perception & 3D Reconstruction

### System Architecture

The perception pipeline is designed to transform 2D sensory inputs into a coherent 3D spatial representation. It consists of two primary stages:

* **Geometric Projection Engine** : A Bird's Eye View (BEV) projection module that maps coordinates between perspective (front-view) and orthographic (top-down) planes using calculated relative camera poses.
* **3D Reconstruction Pipeline** : An iterative workflow that processes RGB-D data through depth unprojection, voxelization for memory optimization, and global-to-local registration to build a unified point cloud model of the environment.

### Technical Highlights

* **Iterative Closest Point (ICP) Implementation** : Features a dual-approach registration system, comparing standard library implementations with a custom-built ICP algorithm for point-to-point and point-to-plane alignment.
* **Relative Pose Calculation** : Dynamically computes transformations between camera frames with varying positions and orientations to ensure accurate projection and spatial consistency.
* **Trajectory Estimation** : Evaluates system accuracy by computing the L2 distance between the estimated camera path (derived from ICP) and the ground truth trajectory.

---

## Module 2: Autonomous Robot Navigation

### System Architecture

The navigation framework utilizes a modular design to automate the transition from raw spatial data to executed motion within the Habitat simulator.

* **Mapping Module** : Generates 2D top-down occupancy maps from semantic 3D point clouds.
* **Path Planning Engine** : A computational core that translates target object requests into optimized paths using sampling-based algorithms.
* **Execution Controller** : Interfaces with the simulator to drive the agent along the planned trajectory while recording navigation performance.

### Technical Highlights

* * *Sampling-based Planning (RRT/RRT* )* *: Implements Rapidly-exploring Random Trees (RRT) and its optimized variant (RRT*) to find near-optimal paths in complex pixel-space environments.
* **Target-Driven Logic** : Supports high-level semantic navigation goals (e.g., "cooktop", "sofa", "stair") by integrating coordinate mapping with pathfinding.

---

## Module 3: Robotic Manipulation & Kinematics

### System Architecture

This module provides a mathematical and algorithmic foundation for controlling a 6-Degree-of-Freedom (DOF) UR5 robot arm.

* **Kinematics Core** : An analytical engine for calculating joint-to-space (FK) and space-to-joint (IK) transformations.
* **Task Orchestration Layer** : A 4-stage manipulation framework consisting of "prepick", "grasping", "preplace", and "insertion" sub-tasks.
* **Deep Learning Integration** : Incorporates Transporter Networks to handle end-to-end perception and decision-making for complex manipulation tasks like block insertion.

### Technical Highlights

* **Jacobian-based Iterative IK** : Implements a robust Inverse Kinematics solver using the Jacobian Pseudo-inverse method, allowing for precise end-effector positioning and orientation.
* **Mathematical Modeling** : Utilizes the Denavit-Hartenberg (D-H) convention to define the geometric structure of the 6-revolute-joint arm and derive the corresponding Jacobian matrix.
* **Transporter Network Framework** : Leverages vision-based manipulation techniques to map observations directly to robotic actions, achieving high success rates in spatial rearrangement tasks.
