# HW2 - A Robot Navigation Framework

This project contains a main script, `main.py`, designed to automate three primary tasks in sequence:
1.  **Task 1**: Generate a 2D top-down map (`map.png`) from a point cloud directory (`--data-root`).
2.  **Task 2**: Plan a path using the RRT or RRT* algorithm and save it as an `.npy` file.
3.  **Task 3**: Launch the Habitat simulator, navigate along the planned path, and record the result as an `.mp4` video.

## Dependencies

Before running `main.py`, ensure the following files are present in the **same directory** and have been modified to be importable by `main.py` (e.g., by renaming their `main()` functions to `run_task1()`, `run_rrt()`, and `run_navigation()`):

* `task1_v4.py`
* `RRT_v7.py`
* `Maps_v4.py`

## How to Run

You can execute the entire workflow using the `main.py` script with various arguments.

### Arguments

* `--data-root`: (Optional) The directory containing `point.npy` and `color0255.npy`.
    * Default: `semantic_3d_pointcloud`
* `--target`: (Required) The target object to plan for and navigate to.
    * Choices: `cooktop`, `sofa`, `cushion`, `stair`, `rack`
* `--start`: (Optional) The RRT starting point in Pixel Coordinates (Format: `"x,y"`).
    * Default: `"235,400"`
* `--use-rrt-star`: (Optional) If this flag is included, the RRT* algorithm will be used (default is RRT).

---

## Command line

### Navigate to 'cooktop' (using RRT)

* Uses the specific starting point `"438,638"` for the cooktop.

```python3 src/main.py --data-root semantic_3d_pointcloud --target cooktop --start "438,638"```

### Navigate to 'sofa', 'cushion', 'rack', 'stair' (using RRT)
```python3 src/main.py --data-root semantic_3d_pointcloud --target sofa --start "235,400"```
```python3 src/main.py --data-root semantic_3d_pointcloud --target cushion --start "235,400"```
```python3 src/main.py --data-root semantic_3d_pointcloud --target rack --start "235,400"```
```python3 src/main.py --data-root semantic_3d_pointcloud --target stair --start "235,400" ```

### Navigate to 'cooktop' (Using RRT*)
```python3 src/main.py --data-root semantic_3d_pointcloud --target cooktop --start "438,638" --use-rrt-star```