# task1_v3.py (修改後)
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os
import json
from PIL import Image

def run_task1(data_root):
    print(f"[Task 1] 正在從 {data_root} 產生地圖...")
    points_path = os.path.join(data_root, 'point.npy')
    colors_path = os.path.join(data_root, "color0255.npy")

    # 檢查檔案是否存在
    if not os.path.exists(points_path) or not os.path.exists(colors_path):
        print(f"錯誤: 在 {data_root} 中找不到 'point.npy' 或 'color0255.npy'")
        return False

    # 讀取點雲數據
    points = np.load(points_path)
    colors = np.load(colors_path)

    # ... (您原本 task1_v3.py 的所有邏輯, 從 "查看y座標最大最小值" 開始) ...
    y_coords = points[:, 1]
    # print("Y-coordinate min:", np.min(y_coords))
    # print("Y-coordinate max", np.max(y_coords))
    valid_points = points[(points[:, 1] > -0.034) & (points[:, 1] < 0.005)]
    valid_colors = colors[(points[:, 1] > -0.034) & (points[:, 1] < 0.005)]
    # print("Valid points shape:", valid_points.shape)
    x = valid_points[:, 0]
    z = valid_points[:, 2]

    map_filename = "map.png"
    transform_info_file = 'map_transform.json'

    plt.figure(figsize=(10, 10))
    plt.scatter(x, z, c=valid_colors / 255, s=1)
    plt.axis('equal')
    plt.axis('off')
    plt.savefig(map_filename, bbox_inches='tight', pad_inches=0)
    # print(f"Saved raw map to {map_filename}")

    saved_map_img = Image.open(map_filename)
    real_width, real_height = saved_map_img.size
    saved_map_img.close()
    # print(f"Map's REAL dimensions are: {real_width} x {real_height}")

    x_min, x_max = np.min(x), np.max(x)
    z_min, z_max = np.min(z), np.max(z)
    scale_x = (real_width - 1) / (x_max - x_min)
    scale_z = (real_height - 1) / (z_max - z_min)

    transform_info = {
        'x_min': x_min, 'x_max': x_max, 'z_min': z_min, 'z_max': z_max,
        'scale_x': scale_x, 'scale_z': scale_z,
        'img_width': real_width, 'img_height': real_height
    }

    with open(transform_info_file, 'w') as f:
        json.dump(transform_info, f, indent=4)

    print(f"[Task 1] 成功儲存 {map_filename} 和 {transform_info_file}")
    
    # 關閉預覽圖，這樣 main.py 才不會卡住
    plt.axis('on') 
    plt.title("2D Semantic Map (Preview)")
    plt.xlabel("X Coordinate")
    plt.ylabel("Z Coordinate")
    plt.show() 
    plt.close()
    return True

# 仍然可以單獨執行
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="2D Semantic Map Construction")
    parser.add_argument('--data-root', type=str, default='semantic_3d_pointcloud')
    args = parser.parse_args()
    
    run_task1(args.data_root)
    
    # 顯示預覽圖 (僅在單獨執行時)
    print("顯示地圖預覽...")
    img = plt.imread('map.png')
    plt.imshow(img)
    plt.axis('on') 
    plt.title("2D Semantic Map (Preview)")
    plt.xlabel("X Coordinate")
    plt.ylabel("Z Coordinate")
    plt.show()