
# python ik.py
# python ik.py -g -vp
# python ik.py -useJT
import argparse, time, os, json
import numpy as np
import math as m
from scipy.spatial.transform import Rotation as R
from scipy.linalg import pinv

# for simulator
import pybullet as p
import pybullet_data

# for geometry information
from hw3_utils.bullet_utils import draw_coordinate, get_matrix_from_pose, get_pose_from_matrix, pose_7d_to_6d, pose_6d_to_7d

# you may use your forward kinematic algorithm to compute 
from fk import your_fk, get_ur5_DH_params

SIM_TIMESTEP = 1.0 / 240.0
TASK2_SCORE_MAX = 40
IK_ERROR_THRESH = 0.02

def cross(a : np.ndarray, b : np.ndarray) -> np.ndarray :
    return np.cross(a, b)

# this is the pybullet version
def pybullet_ik(robot_id, new_pose : list or tuple or np.ndarray, 
                max_iters : int=1000, stop_thresh : float=.001, base_pos=None):
    
    new_pos, new_rot = new_pose[:3], new_pose[3:]

    joint_poses = p.calculateInverseKinematics(
        bodyUniqueId=robot_id,
        endEffectorLinkIndex=10,
        targetPosition=new_pos,
        targetOrientation=new_rot,
        lowerLimits=[-3 * np.pi / 2, -2.3562, -17, -17, -17, -17],
        upperLimits=[-np.pi / 2, 0, 17, 17, 17, 17],
        jointRanges=[np.pi, 2.3562, 34, 34, 34, 34],  # * 6,
        restPoses=np.float32(np.array([-1, -0.5, 0.5, -0.5, -0.5, 0]) * np.pi).tolist(),
        maxNumIterations=max_iters,
        residualThreshold=stop_thresh)
    joint_poses = np.array(joint_poses)

    
    return joint_poses



def your_ik(robot_id, new_pose : list or tuple or np.ndarray, 
                base_pos, max_iters : int=1000, stop_thresh : float=.001):



    joint_limits = np.asarray([
            [-3*np.pi/2, -np.pi/2], # joint1
            [-2.3562, -1],           # joint2
            [-17, 17],              # joint3
            [-17, 17],              # joint4
            [-17, 17],              # joint5
            [-17, 17],              # joint6
        ])

    # get current joint angles and gripper pos, (gripper pos is fixed)
    num_q = p.getNumJoints(robot_id)
    q_states = p.getJointStates(robot_id, range(0, num_q))
    
    tmp_q = np.asarray([x[0] for x in q_states][2:8]) # current joint angles 6d (You only need to modify this)
        
    # -------------------------------------------------------------------------------- #
    # --- TODO: Read the task description                                          --- #
    # --- Task 2 : Compute Inverse-Kinematic Solver of the robot by yourself.      --- #
    # ---          Try to implement `your_ik` function WITHOUT using ANY pybullet  --- #
    # ---          API. (40% for accuracy)                                         --- #
    # --- Note : please modify the code in `your_ik` function.                     --- #
    # -------------------------------------------------------------------------------- #
    
    #### your code ####
    
    # hint : 
    # 1. You may use `your_fk` function and jacobian matrix to do this
    # 2. Be careful when computing the delta x
    # 3. You may use some hyper parameters (i.e., step rate) in optimization loops

    # TODO: update tmp_q
    dh_params = get_ur5_DH_params()     # get the D-H parameter
    
    target_pos = np.asarray(new_pose[:3])   # tranform the target pose to numpy array
    target_quat = np.asarray(new_pose[3:])  # target's quaternion [x, y, z, w]
    R_target = R.from_quat(target_quat)     # 使用 scipy 將目標四元數轉換為旋轉物件，方便計算誤差
    
    q = tmp_q.copy()
    alpha = 0.1     # set a step size (step rate / learning rate)
    
    for _ in range(max_iters):
        
        # 1. 計算 FK: 獲取當前的末端姿態 (7D) 和 Jacobian (6x6)
        current_pose_7d, jacobian = your_fk(dh_params, q, base_pos)

        current_pos = current_pose_7d[:3]
        current_quat = current_pose_7d[3:]
        
        # 2. 計算 6D 誤差向量 (delta_x)
        
        # 2.1 position error e_p
        e_p = target_pos - current_pos
        
        # 2.2 姿態誤差 (e_o): 計算旋轉誤差
        #     將當前四元數也轉換為旋轉物件
        R_current = R.from_quat(current_quat)
        #     計算誤差旋轉：R_error = R_target * R_current_inverse
        R_error = R_target * R_current.inv()
        #     將誤差旋轉轉換為 3D 旋轉向量 (axis-angle)，這對應 Jacobian 的角速度部分
        e_o = R_error.as_rotvec()
        
        # 2.3 組合 6D 誤差向量 [e_p, e_o]
        delta_x = np.concatenate([e_p, e_o])
        
        # 3. 檢查收斂: 如果誤差的 L2 norm 已經小於閾值，提前結束
        if np.linalg.norm(delta_x) < stop_thresh:
            break
            
        # 4. 計算 Jacobian 的偽逆 (Pseudo-Inverse)
        #    (我們在檔案開頭 import 了 scipy.linalg.pinv) [cite: 63]
        J_pinv = pinv(jacobian)
        
        # 5. 計算關節角度的變化量 (delta_q)
        delta_q = J_pinv @ delta_x
        
        # 6. 更新關節角度
        q = q + alpha * delta_q
        
        # 7. 確保關節角度在限制範圍內
        q = np.clip(q, joint_limits[:, 0], joint_limits[:, 1])

    # 迴圈結束，將最終計算出的 q 賦值回 tmp_q
    tmp_q = q

    ###################
    
    # raise NotImplementedError

    return list(tmp_q) # 6 DoF

def your_ik_Jacobian_Transpose(robot_id, new_pose : list or tuple or np.ndarray, 
                base_pos, max_iters : int=1000, stop_thresh : float=.001):



    joint_limits = np.asarray([
            [-3*np.pi/2, -np.pi/2], # joint1
            [-2.3562, -1],           # joint2
            [-17, 17],              # joint3
            [-17, 17],              # joint4
            [-17, 17],              # joint5
            [-17, 17],              # joint6
        ])

    # get current joint angles and gripper pos, (gripper pos is fixed)
    num_q = p.getNumJoints(robot_id)
    q_states = p.getJointStates(robot_id, range(0, num_q))
    
    tmp_q = np.asarray([x[0] for x in q_states][2:8]) # current joint angles 6d (You only need to modify this)
        
    # -------------------------------------------------------------------------------- #
    # --- TODO: Read the task description                                          --- #
    # --- Task 2 : Compute Inverse-Kinematic Solver of the robot by yourself.      --- #
    # ---          Try to implement `your_ik` function WITHOUT using ANY pybullet  --- #
    # ---          API. (40% for accuracy)                                         --- #
    # --- Note : please modify the code in `your_ik` function.                     --- #
    # -------------------------------------------------------------------------------- #
    
    #### your code ####
    
    # hint : 
    # 1. You may use `your_fk` function and jacobian matrix to do this
    # 2. Be careful when computing the delta x
    # 3. You may use some hyper parameters (i.e., step rate) in optimization loops

    # TODO: update tmp_q
    dh_params = get_ur5_DH_params()     # get the D-H parameter
    
    target_pos = np.asarray(new_pose[:3])   # tranform the target pose to numpy array
    target_quat = np.asarray(new_pose[3:])  # target's quaternion [x, y, z, w]
    R_target = R.from_quat(target_quat)     # 使用 scipy 將目標四元數轉換為旋轉物件，方便計算誤差
    
    q = tmp_q.copy()
    
    # --- Transpose 修改 1: 步長 (Alpha) ---
    # 梯度下降法需要一個非常小的步長 (learning rate)
    # 0.1 對它來說太大了，會導致發散
    # 我們嘗試一個很小的值
    alpha = 0.005   # (0.0001) 
    # --- Transpose 修改結束 ---
    
    
    for _ in range(max_iters):
        
        # 1. 計算 FK: 獲取當前的末端姿態 (7D) 和 Jacobian (6x6)
        current_pose_7d, jacobian = your_fk(dh_params, q, base_pos)

        current_pos = current_pose_7d[:3]
        current_quat = current_pose_7d[3:]
        
        # 2. 計算 6D 誤差向量 (delta_x)
        e_p = target_pos - current_pos
        R_current = R.from_quat(current_quat)
        R_error = R_target * R_current.inv()
        e_o = R_error.as_rotvec()
        delta_x = np.concatenate([e_p, e_o])
        
        # 3. 檢查收斂: 如果誤差的 L2 norm 已經小於閾值，提前結束
        if np.linalg.norm(delta_x) < stop_thresh:
            break
            
        # --- Transpose 修改 2: 使用 Jacobian Transpose 取代 pinv ---
        #
        # 原始的 (Pseudo-Inverse):
        # J_pinv = pinv(jacobian)
        #
        # Transpose 方法 (Gradient Descent):
        # delta_q = J.T @ delta_x
        
        J_T = jacobian.T
        delta_q = J_T @ delta_x
        # --- Transpose 修改結束 ---
        
        # 6. 更新關節角度
        q = q + alpha * delta_q
        
        # 7. 確保關節角度在限制範圍內
        q = np.clip(q, joint_limits[:, 0], joint_limits[:, 1])

    # 迴圈結束，將最終計算出的 q 賦值回 tmp_q
    tmp_q = q

    ###################
    return list(tmp_q)
    
    


# TODO: [for your information]
# This function is the scoring function, we will use the same code 
# to score your algorithm using all the testcases
def score_ik(robot, testcase_files : str, visualize : bool=False, use_JT: bool=False):

    testcase_file_num = len(testcase_files)
    ik_score = [TASK2_SCORE_MAX / testcase_file_num for _ in range(testcase_file_num)]
    ik_error_cnt = [0 for _ in range(testcase_file_num)]


    p.addUserDebugText(text = "Scoring Your Inverse Kinematic Algorithm ...", 
                        textPosition = [0.1, -0.6, 1.5],
                        textColorRGB = [1,1,1],
                        textSize = 1.0,
                        lifeTime = 0)

    print("============================ Task 2 : Inverse Kinematic ============================\n")
    for file_id, testcase_file in enumerate(testcase_files):

        f_in = open(testcase_file, 'r')
        ik_dict = json.load(f_in)
        f_in.close()
        
        test_case_name = os.path.split(testcase_file)[-1]

        poses = ik_dict['next_poses']
        cases_num = len(ik_dict['current_joint_poses'])
        
        penalty = (TASK2_SCORE_MAX / testcase_file_num) / (0.3 * cases_num)
        ik_errors = []

        for i in range(cases_num):

            # TODO: check your default arguments of `max_iters` and `stop_thresh` are your best parameters.
            #       We will only pass default arguments of your `max_iters` and `stop_thresh`.
            if use_JT:
                your_joint_poses = your_ik_Jacobian_Transpose(robot.robot_id, poses[i], base_pos=robot._base_position)
            else:
                your_joint_poses = your_ik(robot.robot_id, poses[i], base_pos=robot._base_position)
            
            

            # You can use `pybullet_ik` to see the correct version 
            # your_joint_poses = pybullet_ik(robot.robot_id, poses[i]) 

            gt_pose = poses[i]        

            p.setJointMotorControlArray(bodyUniqueId=robot.robot_id,
                                        jointIndices=robot._joint_name_to_ids.values(),
                                        controlMode=p.POSITION_CONTROL,
                                        targetPositions=your_joint_poses,
                                        positionGains=[0.2] * len(your_joint_poses),
                                        velocityGains=[1] * len(your_joint_poses),
                                        physicsClientId=robot._physics_client_id)
            
            # warmup for 0.1 sec
            for _ in range(int(1 / SIM_TIMESTEP * 0.1)):
                p.stepSimulation()
                time.sleep(SIM_TIMESTEP)


            your_pose = robot.get_eef_pose()

            if visualize:
                color_yours = [[1,0,0], [1,0,0], [1,0,0]]
                color_gt = [[0,1,0], [0,1,0], [0,1,0]]
                draw_coordinate(your_pose, size=0.01, color=color_yours)
                draw_coordinate(gt_pose, size=0.01, color=color_gt)

            ik_error = np.linalg.norm(your_pose - np.asarray(gt_pose), ord=2)
            ik_errors.append(ik_error)
            if ik_error > IK_ERROR_THRESH:
                ik_score[file_id] -= penalty
                ik_error_cnt[file_id] += 1

        ik_score[file_id] = 0.0 if ik_score[file_id] < 0.0 else ik_score[file_id]
        ik_errors = np.asarray(ik_errors)

        score_msg = "- Testcase file : {}\n".format(test_case_name) + \
                    "- Mean Error : {:0.06f}\n".format(np.mean(ik_errors)) + \
                    "- Error Count : {:3d} / {:3d}\n".format(ik_error_cnt[file_id], cases_num) + \
                    "- Your Score Of Inverse Kinematic : {:00.03f} / {:00.03f}\n".format(
                            ik_score[file_id], TASK2_SCORE_MAX / testcase_file_num)
        
        print(score_msg)
    p.removeAllUserDebugItems()

    total_ik_score = 0.0
    for file_id in range(testcase_file_num):
        total_ik_score += ik_score[file_id]
    
    print("====================================================================================")
    print("- Your Total Score : {:00.03f} / {:00.03f}".format(total_ik_score , TASK2_SCORE_MAX))
    print("====================================================================================")

def main(args):

    # ------------------------ #
    # --- Setup simulation --- #
    # ------------------------ #

    # Create pybullet GUI
    visualize = args.gui
    physics_client_id = p.connect(p.GUI if visualize else p.DIRECT)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI,0)
    p.resetDebugVisualizerCamera(
        cameraDistance=1.0,
        cameraYaw=90,
        cameraPitch=0,
        cameraTargetPosition=[0.5, 0.0, 1.0]
    )
    p.resetSimulation()
    p.setPhysicsEngineParameter(numSolverIterations=150)
    p.setTimeStep(SIM_TIMESTEP)
    p.setGravity(0, 0, -9.8)
    p.loadURDF(os.path.join(pybullet_data.getDataPath(), "table/table.urdf"), [0.9, 0.0, 0.0])

    # ------------------- #
    # --- Setup robot --- #
    # ------------------- #

    # goto initial pose
    from pybullet_robot_envs.envs.ur5_envs.ur5_env import ur5Env
    robot = ur5Env(physics_client_id, use_IK=1)

    # -------------------------------------------- #
    # --- Test your Forward Kinematic function --- #
    # -------------------------------------------- #
    
    # warmup for 1 sec
    for _ in range(int(1 / SIM_TIMESTEP * 1)):
        p.stepSimulation()
        time.sleep(SIM_TIMESTEP)

    # ------------------------------------------------------------------ #
    # --- Test your Inverse Kinematic function using one target pose --- #
    # ------------------------------------------------------------------ #
    
    # warmup for 2 secs
    p.addUserDebugText(text = "Warmup for 2 secs ...", 
                        textPosition = [0.1, -0.6, 1.5],
                        textColorRGB = [1,1,1],
                        textSize = 1.0,
                        lifeTime = 0)
    for _ in range(int(1 / SIM_TIMESTEP * 2)):
        p.stepSimulation()
        time.sleep(SIM_TIMESTEP)
    p.removeAllUserDebugItems()

    # test your ik solver
    testcase_files = [
        'test_case/ik_test_case_easy.json',
        'test_case/ik_test_case_medium.json',
        'test_case/ik_test_case_hard.json',
        # 'test_case/ik_test_case_ta1.json',
        # 'test_case/ik_test_case_ta2.json',
    ]

    # ------------------------------------------------------------- #
    # --- Test your Inverse Kinematic function using test cases --- #
    # ------------------------------------------------------------- #

    # scoring your algorithm
    score_ik(robot, testcase_files, visualize=args.visualize_pose, use_JT=args.use_Jacobian_Transpose)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gui', '-g', action='store_true', default=False, help='gui : whether show the window')
    parser.add_argument('--visualize-pose', '-vp', action='store_true', default=False, help='whether show the poses of end effector')
    parser.add_argument('--use_Jacobian_Transpose', '-useJT', action='store_true', default=False)
    args = parser.parse_args()
    main(args)