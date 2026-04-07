
"""
main.py: 主控腳本 (引用版本)
for cooktop:
python3 src/main.py --data-root semantic_3d_pointcloud --target cooktop --start "438,638"   
exclude cooktop:
python3 src/main.py --data-root semantic_3d_pointcloud --target sofa --start "235,400"
python3 src/main.py --data-root semantic_3d_pointcloud --target cushion --start "235,400"
python3 src/main.py --data-root semantic_3d_pointcloud --target rack --start "235,400"
python3 src/main.py --data-root semantic_3d_pointcloud --target stair --start "235,400"      


# 執行完整流程，但使用 RRT* 演算法
python3 src/main.py --data-root semantic_3d_pointcloud --target sofa --start "235,400" --use-rrt-star
"""

import argparse
import sys
import os

try:
    from task1_v4 import run_task1
    from RRT_v7 import run_rrt, SEMANTIC_TARGET_ID_MAP as RRT_TARGETS 
    from navigate_v4 import run_navigation, SEMANTIC_TARGET_ID_MAP as NAV_TARGETS
except ImportError as e:
    print(f"錯誤: 無法 import 必要的 .py 檔案。")
    print(f"請確保 'task1_v4.py', 'RRT_v7.py', 'navigate_v4.py' 都在此目錄下，")
    print(f"並且您已經依照指示修改過它們 (例如，將 main 函式改名為 run_rrt)。")
    print(f"詳細錯誤: {e}")
    sys.exit(1)

# 驗證 RRT 和 Navigate 的目標清單是否一致
if RRT_TARGETS.keys() != NAV_TARGETS.keys():
    print("警告: RRT_v6.py 和 navigate_v3.py 中的 SEMANTIC_TARGET_ID_MAP 目標不一致。")
    print(f"RRT targets: {RRT_TARGETS.keys()}")
    print(f"Nav targets: {NAV_TARGETS.keys()}")

# 使用 RRT 的目標清單作為標準
SUPPORTED_TARGETS = list(RRT_TARGETS.keys())

def main():
    parser = argparse.ArgumentParser()
    
    # --- Task 1 參數 ---
    parser.add_argument('--data-root', type=str, default='semantic_3d_pointcloud', 
                        help="[Task 1] 包含 point.npy 和 color0255.npy 的資料夾路徑")
    
    # --- Task 2 參數 ---
    parser.add_argument('--target', type=str, required=True, 
                        choices=SUPPORTED_TARGETS,
                        help="[Task 2 & 3] 要規劃與導航的目標物件")
    parser.add_argument('--start', type=str, default="235,400", help="[Task 2] RRT 在 Pixel 座標中的起始點, 格式: 'x,y'")
    # parser.add_argument('--start', type=str, default="436,595")  # for cooktop target
    parser.add_argument('--use-rrt-star', action='store_true', help="[Task 2] 使用 RRT* 演算法 (預設為 RRT)")

    args = parser.parse_args()

    print("="*50)
    print("步驟 1: 執行 Task 1 (地圖建立)...")
    print("="*50)
    
    # 呼叫 Task 1 的函式
    # 我們也檢查 map.png 和 map_transform.json 是否已經存在

    task1_success = run_task1(args.data_root)

    if not task1_success:
        print("\n步驟 1 失敗。無法建立地圖檔案。")
        sys.exit(1)

    print("\n" + "="*50)
    print("步驟 2: 執行 Task 2 (RRT 路徑規劃)...")
    print("="*50)
    
    # 呼叫 Task 2 (RRT) 的函式
    rrt_npy_path = run_rrt(args.target, args.start, args.use_rrt_star)

    if rrt_npy_path is None:
        print(f"\n步驟 2 失敗。無法找到通往 '{args.target}' 的路徑。")
        sys.exit(1)

    print(f"\n步驟 2 成功。路徑儲存於: {rrt_npy_path}")

    print("\n" + "="*50)
    print("步驟 3: 執行 Task 3 (Habitat 導航)...")
    print("="*50)
    
    # 呼叫 Task 3 (Navigate) 的函式
    try:
        nav_success = run_navigation(rrt_npy_path, args.target)
        
        if not nav_success:
            print("\n步驟 3 導航過程中發生錯誤。")
            sys.exit(1)
            
    except Exception as e:
        print(f"\n步驟 3 執行時發生未預期的嚴重錯誤: {e}")
        print("這通常是因為 Habitat-sim 環境設定問題 (例如找不到 replica_v1/apartment_0 場景)。")
        print("請確保您已正確安裝 habitat-sim 並下載了所需的場景資料。")
        sys.exit(1)

    print("\n" + "="*50)
    print("所有步驟執行完畢！")
    print(f"  地圖: map.png, map_transform.json")
    print(f"  RRT 路徑: {rrt_npy_path}")
    print(f"  導航影片: {args.target}.mp4")
    print("="*50)
    
    if nav_success:
        video_filename = f"{args.target}.mp4"
        video_path = os.path.abspath(video_filename) # 取得絕對路徑
        
        if os.path.exists(video_path):
            try:
                if sys.platform == "win32":
                    # Windows
                    os.startfile(video_path)
                elif sys.platform == "darwin":
                    # macOS (您應該是這個)
                    os.system(f'open "{video_path}"') 
                else:
                    # Linux
                    os.system(f'xdg-open "{video_path}"')
            except Exception as e:
                print(f"無法自動播放影片: {e}")
                print(f"請手動開啟: {video_path}")


if __name__ == "__main__":
    main()