
# final version
# 優化RRT, 減少他的隨機性
# python3 RRT_v6.py --target cooktop
import numpy as np
import matplotlib.pyplot as plt
import argparse
import random
import math
import cv2
import pandas as pd
import json
import os

SEMANTIC_TARGET_ID_MAP = {
    "rack": 66,
    "cushion": 29,
    "sofa": 76,
    "stair": 77,
    "cooktop": 32,
}

""" 定義一個Node class 來存儲點的座標和父節點 """
class Node:
    def __init__(self, x, y):
        self.x = x  # x座標
        self.y = y  # y座標 (Pixel 座標, Y=0 在頂部)
        self.parent = None  # 父節點, 用於存儲路徑
        self.cost = 0.0     # 從start_node 到此節點的總成本
        
def distance(p1, p2):   # 定義歐幾里得距離
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

# 查看是否會碰撞
def is_collision(node, grid):
    # 檢查邊界
    if not (0 <= node.x < grid.shape[1] and 0 <= node.y < grid.shape[0]):
        return True # 超出邊界視為碰撞
    
    # 檢查是否碰到障礙物 (grid[y, x])
    # 我們將 node 座標四捨五入為最接近的整數索引
    y_idx = int(round(node.y))
    x_idx = int(round(node.x))
    
    # 再次檢查索引是否在邊界內 (因為 round 可能會 +1)
    if not (0 <= x_idx < grid.shape[1] and 0 <= y_idx < grid.shape[0]):
        return True
    
    # in create_occupancy_grid(), value != 128 是 True，轉換為 int 後變成 1
    if grid[y_idx, x_idx] == 1:
        return True
    return False

def is_path_collision(node_from, node_to, grid, num_steps=50):
    """
    檢查兩個節點之間的直線路徑是否會穿過障礙物。
    """
    x_points = np.linspace(node_from.x, node_to.x, num_steps)
    y_points = np.linspace(node_from.y, node_to.y, num_steps)
    
    # 檢查路徑上的每一個採樣點 (跳過第一個點, 因為它已知是安全的)
    for i in range(1, len(x_points)):
        check_node = Node(x_points[i], y_points[i])
        if is_collision(check_node, grid):
            return True # 路徑上有碰撞！
            
    return False # 路徑安全

def map_target_point(target):
    """
    根據目標名稱 (target string) 返回一個手動定義的、
    可到達的 Node 物件作為 RRT 的終點。
    """
    goal_coords = None # 用來暫存 (x, y) tuple
    
    if target == "sofa" or target == "cushion":
        goal_coords = (356, 127)
        
    elif target == "cooktop":
        goal_coords = (303, 550)
    
    elif target == "stair":
        goal_coords = (573, 140)  
    
    elif target == "rack":
        goal_coords = (480, 319)
        
    # 檢查是否找到了座標
    if goal_coords is None:
        raise ValueError(f"未定義的目標名稱: '{target}'. \n請在 RRT.py 的 map_target_point 函式中將這個 target 加入一個 elif 條件和 (x, y) 座標。")
    
    # 將 (x, y) tuple 轉換為 Node 物件並回傳
    return Node(goal_coords[0], goal_coords[1])
        

def RRT(start_node, goal_node, occupancy_grid, step_size=20, max_iter=2000, goal_bias_prob=0.15):
    node_list = [start_node]
    map_height, map_width = occupancy_grid.shape
    
    for i in range(max_iter):
        if random.random() < goal_bias_prob:
            rand_node = goal_node 
        else:
            rand_node = Node(random.uniform(0, map_width), random.uniform(0, map_height))
        nearest_node = min(node_list, key = lambda node: distance(node, rand_node))
        
        theta = math.atan2(rand_node.y - nearest_node.y, rand_node.x - nearest_node.x)
        new_node = Node(nearest_node.x + step_size * math.cos(theta),
                        nearest_node.y + step_size * math.sin(theta))
        new_node.parent = nearest_node
        
        if not is_collision(new_node, occupancy_grid) and \
           not is_path_collision(nearest_node, new_node, occupancy_grid):
            node_list.append(new_node)
            # 如果路徑暢通, 且距離夠近, 則連接成功
            if not is_path_collision(new_node, goal_node, occupancy_grid):
                if distance(new_node, goal_node) < step_size:
                    goal_node.parent = new_node
                    node_list.append(goal_node) # [BUG 2 FIX] 應該是加入 goal_node
                    print(f"成功找到路徑！迭代次數: {i+1}")
                    break # 成功，跳出迴圈
    path = []
    node = goal_node
    while node is not None:
        path.append([node.x, node.y])
        node = node.parent
        
    if not path or path[-1] != [start_node.x, start_node.y]:
        print("未找到有效路徑。")
        return node_list, []
    return node_list, np.array(path[::-1])

def find_neighbors(node, node_list, radius):
    """
    在 node_list 中找到 node 周圍半徑 radius 內的所有鄰居。
    """
    neighbors = []
    for n in node_list:
        if distance(node, n) < radius:
            neighbors.append(n)
    return neighbors

def update_costs(node, node_list):
    """
    (遞迴)
    當一個節點的 parent 被重佈線 (rewire) 時，
    我們必須更新它所有 "子孫" 節點的成本。
    """
    # 這是 O(N^2) 的，但對於此作業足夠了
    for n in node_list:
        if n.parent == node:
            # 新成本 = 父節點的新成本 + 連到父節點的距離
            n.cost = node.cost + distance(node, n)
            # 遞迴更新
            update_costs(n, node_list)
            
def RRT_star(start_node, goal_node, occupancy_grid, 
             step_size=10, max_iter=2000, goal_bias_prob=0.2,
             search_radius=50.0): # ⬅️ [!! 新增 RRT* 參數 !!]
    
    node_list = [start_node] # start_node.cost 預設為 0
    map_height, map_width = occupancy_grid.shape
    
    for i in range(max_iter):
        # --- 1. 採樣 (與 RRT 相同) ---
        if random.random() < goal_bias_prob:
            rand_node = goal_node 
        else:
            rand_node = Node(random.uniform(0, map_width), random.uniform(0, map_height))
            
        # --- 2. 找到最近的節點並延伸 ---
        nearest_node = min(node_list, key = lambda node: distance(node, rand_node))
        
        theta = math.atan2(rand_node.y - nearest_node.y, rand_node.x - nearest_node.x)
        new_node = Node(nearest_node.x + step_size * math.cos(theta),
                        nearest_node.y + step_size * math.sin(theta))
        
        # --- [!! RRT* 核心修改 !!] ---
        
        # 2a. 如果 new_node 本身就在障礙物裡，直接放棄
        if is_collision(new_node, occupancy_grid):
            continue

        # --- 3. 選擇最佳父節點 (Choose Best Parent) ---
        
        # 找到 new_node 附近的所有 "鄰居"
        neighbors = find_neighbors(new_node, node_list, search_radius)
        
        # 確保 "最近的節點" 總是被納入考慮
        if nearest_node not in neighbors:
            neighbors.append(nearest_node)

        # 預設父節點為 nearest_node
        best_parent = nearest_node
        min_cost = nearest_node.cost + distance(nearest_node, new_node)
        
        # 檢查所有鄰居，看是否有 "更便宜" 的路徑
        for neighbor in neighbors:
            potential_cost = neighbor.cost + distance(neighbor, new_node)
            
            if potential_cost < min_cost and \
               not is_path_collision(neighbor, new_node, occupancy_grid):
                
                # 找到一個更好的父節點！
                min_cost = potential_cost
                best_parent = neighbor
        
        # 檢查從 "最佳" 父節點來的路徑是否安全
        if is_path_collision(best_parent, new_node, occupancy_grid):
            continue # 如果連最佳路徑都不安全，放棄此 new_node

        # 設置 new_node 的 parent 和 cost
        new_node.parent = best_parent
        new_node.cost = min_cost
        node_list.append(new_node)

        # --- 4. 重佈線 (Rewiring) ---
        for neighbor in neighbors:
            # 我們不重佈線 new_node 的 "父節點"
            if neighbor == best_parent:
                continue
            
            # 檢查：如果這個 neighbor "改道" 經過 new_node, 成本會不會更低？
            potential_new_cost = new_node.cost + distance(new_node, neighbor)
            
            if potential_new_cost < neighbor.cost and \
               not is_path_collision(new_node, neighbor, occupancy_grid):
                
                # 重佈線！
                neighbor.parent = new_node
                neighbor.cost = potential_new_cost
                
                # [!!] 關鍵：更新所有 "子孫" 的成本 [!!]
                update_costs(neighbor, node_list)

    # --- 5. 找到最佳路徑 (在所有迭代結束後) ---
    print(f"RRT* 迭代 {max_iter} 次完成。正在尋找最佳路徑...")
    
    # 找到所有可以 "安全" 連接到終點的節點
    nodes_near_goal = []
    for node in node_list:
        if not is_path_collision(node, goal_node, occupancy_grid):
            nodes_near_goal.append(node)

    if not nodes_near_goal:
        print("未找到有效路徑。")
        return node_list, []

    # 找到 "總成本" 最低的節點 (路徑成本 + 連到終點的成本)
    best_node = min(nodes_near_goal, key=lambda n: n.cost + distance(n, goal_node))
    
    # 手動連接終點
    goal_node.parent = best_node
    goal_node.cost = best_node.cost + distance(best_node, goal_node)
    node_list.append(goal_node)
    print(f"成功找到路徑！總成本: {goal_node.cost:.2f}")

    # --- 6. 回溯路徑 (與 RRT 相同) ---
    path = []
    node = goal_node
    while node is not None:
        path.append([node.x, node.y])
        node = node.parent
        
    if not path or path[-1] != [start_node.x, start_node.y]:
        print("未找到有效路徑 (回溯失敗)。")
        return node_list, []
        
    return node_list, np.array(path[::-1])
        
def create_occupancy_grid(map_image, start_px, obstacle_threshold=240):
    gray_map = cv2.cvtColor(map_image, cv2.COLOR_BGR2GRAY)
    _, binary_map = cv2.threshold(gray_map, obstacle_threshold, 255, cv2.THRESH_BINARY_INV)

    h, w = binary_map.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)
    flood_fill_map = binary_map.copy()

    # 步驟 1: 取得傳入的 (x, y_cv) 座標
    start_cv_x = start_px[0]
    start_cv_y = start_px[1]
    
    
    # 步驟 3: 直接使用 (x, y_cv) 格式設定 seed_point
    # (注意: cv2.floodFill 接受的 seed_point 格式是 (x, y))
    seed_point_cv = (start_cv_x, start_cv_y)
    
    # 步驟 4: 呼叫 OpenCV 函式
    cv2.floodFill(flood_fill_map, mask, seed_point_cv, 128)

    # 步驟 5: 建立障礙網格圖
    occupancy_grid = (flood_fill_map != 128).astype(int)
    return occupancy_grid

# 將 main() 函式修改如下
def run_rrt(target, start_str, use_rrt_star=False):
    print(f"[Task 2] 正在規劃路徑 (演算法: {'RRT*' if use_rrt_star else 'RRT'})...")
    
    map_image = cv2.imread("map.png")
    if map_image is None:
        print("錯誤: 找不到 map.png, 請先執行 task1.py")
        return None # 回傳 None 表示失敗
    map_image_rgb = cv2.cvtColor(map_image, cv2.COLOR_BGR2RGB)

    try:
        start_px = tuple(map(int, start_str.split(',')))
    except ValueError:
        print(f"錯誤: 無效的起始座標 '{start_str}'。請使用 'x,y' 格式。")
        return None
        
    start_node = Node(start_px[0], start_px[1])
    
    occupancy_grid = create_occupancy_grid(map_image, start_px)
    
    kernel = np.ones((8, 8), np.uint8)
    grid_for_dilation = occupancy_grid.astype(np.uint8) * 255
    inflated_grid_dilated = cv2.dilate(grid_for_dilation, kernel, iterations=1)
    inflated_occupancy_grid = (inflated_grid_dilated > 0).astype(int)
    
    # print("正在將佔用網格圖儲存為 'debug_occupancy_grid.png'...")
    # debug_image_data = (1 - occupancy_grid) * 255
    # cv2.imwrite("debug_occupancy_grid.png", debug_image_data.astype(np.uint8))
    # print("...除錯網格圖已儲存。")

    goal_node = map_target_point(target=target)
    print(f"** RRT終點, 像素座標: ({goal_node.x:.0f}, {goal_node.y:.0f}) **")

    if use_rrt_star:
        print("正在執行 RRT* 演算法...")
        node_list, path_px = RRT_star(start_node, goal_node, inflated_occupancy_grid, 
                                      step_size=20, max_iter=5000, goal_bias_prob=0.1, 
                                      search_radius=50.0)
    else:
        print("正在執行 RRT 演算法...")
        node_list, path_px = RRT(start_node, goal_node, inflated_occupancy_grid)
    
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    
    if len(path_px) > 0:
        print("路徑找到！正在儲存與繪製結果...")
        
        output_path_npy = f'{output_dir}/{target}_path_pixel.npy'
        output_path_png = f'{output_dir}/{target}_rrt_result_pixel.png'
        
        np.save(output_path_npy, path_px)
        print(f"路徑已儲存至 {output_path_npy}")

        # ... (您原本的繪圖邏輯) ...
        plt.figure(figsize=(12, 12))
        plt.imshow(map_image_rgb)
        all_nodes_x = [node.x for node in node_list]
        all_nodes_y = [node.y for node in node_list]
        plt.scatter(all_nodes_x, all_nodes_y, color='magenta', s=10, zorder=3)
        path_nodes = set()
        current_node = goal_node
        while current_node is not None:
            path_nodes.add(current_node)
            current_node = current_node.parent
        path_drawn = False
        tree_drawn = False
        for node in node_list:
            if node.parent is not None:
                is_on_path = (node in path_nodes) and (node.parent in path_nodes)
                if is_on_path:
                    plt.plot([node.parent.x, node.x], [node.parent.y, node.y], 
                             color='red', linewidth=2.5, zorder=2, 
                             label='Final Path' if not path_drawn else "")
                    path_drawn = True
                else:
                    plt.plot([node.parent.x, node.x], [node.parent.y, node.y], 
                             color='black', linewidth=1.5, alpha=0.8, zorder=1,
                             label='RRT Tree' if not tree_drawn else "")
                    tree_drawn = True
        plt.scatter(start_node.x, start_node.y, color='lime', s=80, edgecolors='black', zorder=5, label='Starting Point')
        handles, labels = plt.gca().get_legend_handles_labels()
        handles.append(plt.scatter([], [], s=10, color='magenta', label='RRT Nodes'))
        labels.append('RRT Nodes')
        plt.legend(handles=handles, labels=labels)
        plt.xlabel("X Pixel")
        plt.ylabel("Y Pixel (Y=0 at Top)")
        plt.title(f"RRT Path Planning to '{target}' (Pixel Coordinates)")
        plt.axis('equal')
        plt.savefig(output_path_png)
        
        plt.show()
        plt.close()
        print(f"結果圖已儲存至 {output_path_png}")
        
        return output_path_npy # 成功，回傳 .npy 路徑
        
    else:
        # ... (您原本的 RRT 失敗繪圖邏輯) ...
        print("RRT failed to find a path. Displaying map and points.")
        plt.figure(figsize=(12, 12))
        plt.imshow(map_image_rgb)
        all_nodes_x = [node.x for node in node_list]
        all_nodes_y = [node.y for node in node_list]
        plt.scatter(all_nodes_x, all_nodes_y, color='magenta', s=10, zorder=3, label='RRT Nodes')
        for node in node_list:
            if node.parent is not None:
                plt.plot([node.parent.x, node.x], [node.parent.y, node.y], 
                         color='black', linewidth=1.5, alpha=0.8, zorder=1)
        plt.scatter(start_node.x, start_node.y, 
                    color='lime', s=80, edgecolors='black', zorder=5, label='Start Point')
        plt.scatter(goal_node.x, goal_node.y, 
                    color='red', s=80, marker='X', zorder=5, label='RRT Goal (Unreachable)')
        plt.legend()
        plt.xlabel("X Pixel")
        plt.ylabel("Y Pixel (Y=0 at Top)")
        plt.title(f"RRT FAILED to find path to {target}")
        plt.axis('equal')
        plt.savefig(f'results/{target}_rrt_FAILED_pixel.png')
        plt.show()
        plt.close()
        
        return None # 失敗，回傳 None

# 讓這個檔案仍然可以單獨執行
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Part 2: RRT Path Planning")
    parser.add_argument('--target', type=str, required=True, help="要搜尋的目標類別, e.g., 'cooktop'")
    parser.add_argument('--start', type=str, default="235,400", help="Pixel 座標中的起始點 (Y=0 在頂部), 格式: 'x,y'")
    # parser.add_argument('--start', type=str, default="438,638", help="Pixel 座標中的起始點 (Y=0 在頂部), 格式: 'x,y'")  # for cooktop target
    # 新增 RRT* 參數
    parser.add_argument('--use-rrt-star', action='store_true', help="使用 RRT* 演算法而非 RRT")
    args = parser.parse_args()

    # 呼叫修改後的函式
    npy_path = run_rrt(args.target, args.start, args.use_rrt_star)
    
    if npy_path:
        print(f"\n單獨執行 RRT_v7.py 成功。")
        print(f"路徑檔: {npy_path}")
        print("顯示結果圖...")
        img_path = npy_path.replace('.npy', '_result_pixel.png')
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            plt.imshow(img)
            plt.show()
    else:
        print(f"\n單獨執行 RRT_v7.py 失敗。")
        print("顯示失敗圖...")
        img_path = f'results/{args.target}_rrt_FAILED_pixel.png'
        if os.path.exists(img_path):
            img = plt.imread(img_path)
            plt.imshow(img)
            plt.show()