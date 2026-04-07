# python3 navigate_v3.py --pixel_path results/stair_path_pixel.npy --target stair
# python3 navigate_v3.py --pixel_path results/sofa_path_pixel.npy --target sofa
# python3 navigate_v3.py --pixel_path results/cooktop_path_pixel.npy --target cooktop
# python3 navigate_v3.py --pixel_path results/cushion_path_pixel.npy --target cushion
# python3 navigate_v3.py --pixel_path results/rack_path_pixel.npy --target rack
# final version
import numpy as np 
from PIL import Image
import habitat_sim
from habitat_sim.utils.common import d3_40_colors_rgb
import cv2
import os
import argparse
import math
import json 

# --- TODO: Part 3 - 語義 ID 對應 ---
SEMANTIC_TARGET_ID_MAP = {
    "rack": 66,
    "cushion": 29,
    "sofa": 76,
    "stair": 77,
    "cooktop": 32,
}
# --- END TODO ---

# 這是我們要載入的場景
test_scene = "replica_v1/apartment_0/habitat/mesh_semantic.ply"

sim_settings = {
    "scene": test_scene,  # Scene path
    "default_agent": 0,  # Index of the default agent
    "sensor_height": 1.5,  # Height of sensors in meters, relative to the agent
    "width": 512,  # Spatial resolution of the observations
    "height": 512,
    "sensor_pitch": 0,  # sensor pitch (x rotation in rads)
}

def transform_rgb_bgr(image):
    return image[:, :, [2, 1, 0]]

def make_simple_cfg(settings):
    # simulator backend
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = settings["scene"]
    # agent
    agent_cfg = habitat_sim.agent.AgentConfiguration()

    # --- Sensor Specifications ---
    # (Sensor specs are correct and unchanged)
    rgb_sensor_spec = habitat_sim.CameraSensorSpec()
    rgb_sensor_spec.uuid = "color_sensor"
    rgb_sensor_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_sensor_spec.resolution = [settings["height"], settings["width"]]
    rgb_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
    rgb_sensor_spec.orientation = [settings["sensor_pitch"], 0.0, 0.0]
    rgb_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    depth_sensor_spec = habitat_sim.CameraSensorSpec()
    depth_sensor_spec.uuid = "depth_sensor"
    depth_sensor_spec.sensor_type = habitat_sim.SensorType.DEPTH
    depth_sensor_spec.resolution = [settings["height"], settings["width"]]
    depth_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
    depth_sensor_spec.orientation = [settings["sensor_pitch"], 0.0, 0.0]
    depth_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    semantic_sensor_spec = habitat_sim.CameraSensorSpec()
    semantic_sensor_spec.uuid = "semantic_sensor"
    semantic_sensor_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
    semantic_sensor_spec.resolution = [settings["height"], settings["width"]]
    semantic_sensor_spec.position = [0.0, settings["sensor_height"], 0.0]
    semantic_sensor_spec.orientation = [settings["sensor_pitch"], 0.0, 0.0]
    semantic_sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    agent_cfg.sensor_specifications = [rgb_sensor_spec, depth_sensor_spec, semantic_sensor_spec]


    # --- [!! Bug 2 的根源 !!] ---
    # 你的日誌 [13:36:16] 顯示:
    agent_cfg.action_space = {
        "move_forward": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=0.05) 
        ),
        "turn_left": habitat_sim.agent.ActionSpec(
            "turn_left", habitat_sim.agent.ActuationSpec(amount=2.0) # ⬅️ 這個動作實際上是「向右轉」
        ),
        "turn_right": habitat_sim.agent.ActionSpec(
            "turn_right", habitat_sim.agent.ActuationSpec(amount=2.0)  # ⬅️ 這個動作實際上是「向左轉」
        ),
    }
    # -----------------------------------------------------------

    return habitat_sim.Configuration(sim_cfg, [agent_cfg])

def apply_target_highlight(rgb_obs, semantic_obs, target_id):
    # (This function is correct and unchanged)
    if target_id is None:
        return rgb_obs
    mask_color = np.array([0, 0, 255], dtype=np.uint8) 
    target_mask = (semantic_obs == target_id)
    highlighted_img = rgb_obs.copy()
    alpha = 0.5
    highlighted_img[target_mask] = (
        highlighted_img[target_mask] * (1 - alpha) + mask_color * alpha
    ).astype(np.uint8)
    return highlighted_img


def pixel_to_world(x_px, y_px, transform_info):
    """
    將 Pixel 座標 (Y=0 在頂部) 轉換為最終的 Habitat 世界座標。
    
    步驟 1: 將 pixel 轉回 task1_v2.py 的 raw 座標
    步驟 2: 將 raw 座標 * 10000.0 / 255.0 轉為 Habitat 座標
    """
    
    # 確保 JSON 檔案包含我們需要的所有鍵
    required_keys = ["x_min", "z_min", "x_max", "z_max", "scale_x", "scale_z"]
    if not all(key in transform_info for key in required_keys):
        raise KeyError(f"map_transform.json is missing one of {required_keys}")

    x_min = transform_info["x_min"]
    z_min = transform_info["z_min"]
    z_max = transform_info["z_max"]
    scale_x = transform_info["scale_x"]
    scale_z = transform_info["scale_z"]

    if scale_x == 0 or scale_z == 0:
        raise ValueError("scale_x or scale_z cannot be zero.")

    # Pixel 座標 -> Raw 座標 (使用 map_transform.json)
    raw_x = (x_px / scale_x) + x_min
    raw_z = z_max - (y_px / scale_z)

    # Raw 座標 -> Habitat 座標 (使用 10000.0 / 255.0) PDF 中的公式 
    scale_factor = 10000.0 / 255.0
    
    habitat_x = raw_x * scale_factor
    habitat_z = raw_z * scale_factor

    return (habitat_x, habitat_z)
# --- [!! 最終 Bug 1 修復結束 !!] ---


def run_navigation(pixel_path, target):
    print(f"[Task 3] 正在啟動 Habitat 模擬器以導航至 '{target}'...")

    # --- 1. 初始化模擬器 ---
    cfg = make_simple_cfg(sim_settings)
    sim = habitat_sim.Simulator(cfg)
    agent = sim.initialize_agent(sim_settings["default_agent"])

    transform_file = 'map_transform.json' 
    if not os.path.exists(transform_file):
        print(f"錯誤: 找不到座標轉換檔案 {transform_file}")
        sim.close()
        return False
    with open(transform_file, 'r') as f:
        transform_info = json.load(f)
    print("Loaded map_transform.json")
    
    
    # --- 2. 載入 RRT像素座標路徑 (2D) ---
    if not os.path.exists(pixel_path):
        print(f"錯誤: RRT 路徑檔案找不到於 {pixel_path}")
        sim.close()
        return False
    pixel_waypoints_2d = np.load(pixel_path)
    print(f"載入 RRT 路徑，包含 {len(pixel_waypoints_2d)} 個 2D 像素路徑點。")
    if len(pixel_waypoints_2d) == 0:
        print("錯誤: 路徑檔案是空的。")
        sim.close()
        return False

    # --- 2.5. 轉換座標 ---
    print("正在將像素路徑點轉換為世界座標...")
    habitat_waypoints_world_2d = []
    for p in pixel_waypoints_2d:
        x_px, y_px = p[0], p[1]
        x_world, z_world = pixel_to_world(x_px, y_px, transform_info)
        habitat_waypoints_world_2d.append( np.array([x_world, z_world]) )
    print(f"成功轉換 {len(habitat_waypoints_world_2d)} 個路徑點至世界座標。")

    # --- 3. 將 2D 世界座標 "貼齊" 到 3D NavMesh ---
    print("正在將 2D 世界座標貼齊至 3D NavMesh...")
    habitat_waypoints_3d = []
    for pos_2d in habitat_waypoints_world_2d: 
        guess_point_3d = np.array([pos_2d[0], 0.0, pos_2d[1]])
        snapped_point_3d = sim.pathfinder.snap_point(guess_point_3d)
        habitat_waypoints_3d.append(snapped_point_3d)
    print(f"成功貼齊 {len(habitat_waypoints_3d)} 個路徑點至 3D。")
    
    # --- 4. 設置 Agent 起始狀態 ---
    start_pos_3d = habitat_waypoints_3d[0]
    agent_state = habitat_sim.AgentState()
    agent_state.position = np.array(start_pos_3d)
    agent.set_state(agent_state)
    print(f"Agent 起始於: {agent_state.position}")
    
    scene_semantic_info_path = test_scene.replace("mesh_semantic.ply", "info_semantic.json")
    if not os.path.exists(scene_semantic_info_path):
        print(f"錯誤: 語意資訊檔案找不到於 {scene_semantic_info_path}")
        sim.close()
        return False
    # print(f"Loading semantic mapping from: {scene_semantic_info_path}")
    with open(scene_semantic_info_path, "r") as f:
        annotations = json.load(f)
    instance_id_to_class_id = np.array(annotations["id_to_label"])

    # --- 5. 準備影片錄製和語義 ID ---
    video_frames = []
    video_filename = f"{target}.mp4"
    if os.path.exists(video_filename):
        os.remove(video_filename) 
    target_semantic_id = SEMANTIC_TARGET_ID_MAP.get(target)
    if target_semantic_id is None:
        print(f"警告: 找不到 '{target}' 的語意 ID。目標將不會被突顯。")
    else:
        print(f"目標 '{target}' 的語意 ID: {target_semantic_id}")

    # --- 6. 自動導航迴圈 ---
    print("開始導航...")
    
    distance_threshold = 0.06
    angle_threshold_deg = 3   
    
    for i, target_pos_3d in enumerate(habitat_waypoints_3d[1:]):
        print(f"正在導航至路徑點 {i+1}/{len(habitat_waypoints_3d)-1} at {target_pos_3d}...")
        
        min_distance_so_far = float('inf') 
        stuck_counter = 0
        max_stuck_frames = 70

        while True:
            agent_state = agent.get_state()
            agent_pos = agent_state.position
            
            distance_to_target = np.linalg.norm(
                np.array([agent_pos[0], agent_pos[2]]) - 
                np.array([target_pos_3d[0], target_pos_3d[2]])
            )
            if distance_to_target < distance_threshold:
                print("抵達路徑點。")
                break 

            forward_vec = -agent.scene_node.transformation.backward
            forward_vec_2d = np.array([forward_vec[0], forward_vec[2]])
            dir_to_target_3d = target_pos_3d - agent_pos
            dir_to_target_2d = np.array([dir_to_target_3d[0], dir_to_target_3d[2]])
            angle_forward_rad = math.atan2(forward_vec_2d[1], forward_vec_2d[0])
            angle_target_rad = math.atan2(dir_to_target_2d[1], dir_to_target_2d[0])
            angle_diff_rad = angle_target_rad - angle_forward_rad
            if angle_diff_rad > np.pi: angle_diff_rad -= 2 * np.pi
            if angle_diff_rad < -np.pi: angle_diff_rad += 2 * np.pi
            angle_diff_deg = np.degrees(angle_diff_rad)
            
            if abs(angle_diff_deg) > angle_threshold_deg:
                action = "turn_right" if angle_diff_deg > 0 else "turn_left"
            else:
                action = "move_forward"
            
            progress_threshold = 0.001
            
            if (min_distance_so_far - distance_to_target) > progress_threshold:
                min_distance_so_far = distance_to_target
                stuck_counter = 0 
            else:
                stuck_counter += 1
                
            if stuck_counter > max_stuck_frames:
                print(f"  [警告] 卡住 {max_stuck_frames} 幀。跳過此路徑點。")
                break
            
            # [DEBUG PRINT]
            # print(f"dist: {distance_to_target:.4f}, angle: {angle_diff_deg:.2f}, action: {action}, stuck: {stuck_counter}")

            observations = sim.step(action)
            rgb_frame = transform_rgb_bgr(observations["color_sensor"])
            semantic_obs = observations["semantic_sensor"]
            semantic_class_obs = instance_id_to_class_id[semantic_obs]
            highlighted_frame = apply_target_highlight(rgb_frame, semantic_class_obs, target_semantic_id)
            video_frames.append(highlighted_frame)
            
    print("導航結束。")

    # --- 7. 儲存影片 ---
    if not video_frames:
        print("沒有錄製到任何幀，影片將不會被儲存。")
        sim.close()
        return False
        
    print(f"正在儲存影片至 {video_filename}...")
    height, width, _ = video_frames[0].shape
    video_writer = cv2.VideoWriter(
        video_filename,
        cv2.VideoWriter_fourcc(*'mp4v'),
        10,  # FPS
        (width, height)
    )
    for frame in video_frames:
        video_writer.write(frame)
    video_writer.release()
    print(f"[Task 3] 影片成功儲存至 {video_filename}")
    sim.close()
    return True

# 讓這個檔案仍然可以單獨執行
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--pixel_path', type=str, required=True, help="Path to the .npy file...")
    parser.add_argument('--target', type=str, required=True,  choices=SEMANTIC_TARGET_ID_MAP.keys(), help=f"Target category name. ...")
    args = parser.parse_args()
    
    # 呼叫修改後的函式
    run_navigation(args.pixel_path, args.target)