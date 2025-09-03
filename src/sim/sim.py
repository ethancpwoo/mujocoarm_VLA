import logging
import numpy as np
import mujoco
import mujoco.viewer
import time

from scipy.spatial.transform import Rotation

from src.inversekinematics.ik import IK
from src.sim.camera import Camera

def rotation_matrix_to_euler_angles(R):
    # Assuming the rotation matrix is proper and no scaling
    sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)  # scaling factor for Y-axis
    singular = sy < 1e-6  # Check for singularity (Gimbal lock)

    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])  # Roll (rotation around X-axis)
        y = np.arctan2(-R[2, 0], sy)  # Pitch (rotation around Y-axis)
        z = np.arctan2(R[1, 0], R[0, 0])  # Yaw (rotation around Z-axis)
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])  # Roll (rotation around X-axis)
        y = np.arctan2(-R[2, 0], sy)  # Pitch (rotation around Y-axis)
        z = 0  # Yaw is undefined in this case
    # return x, y, z
    return np.degrees(x), np.degrees(y), np.degrees(z) 

class ArmEnv():
    def __init__(self):
        path = 'src/armx7/scene.xml'
        with open(path, 'r') as f:
            xml = f.read()

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:7] = [0, 0.427, 0, 0.357, 0, -0.0109, 1.57]
        self.data.ctrl[:7] = [0, 0.427, 0, 0.357, 0, -0.0109, 1.57]
        self.paused = False
        args = {'cam_width': 480, 'cam_height': 480}
        self.camera = Camera(args, self.model, self.data, "cam")
        self.logging = logging.basicConfig(filename='app.log',  # File name to store logs
                    level=logging.DEBUG,  # Minimum level of logs to capture
                    format='%(asctime)s - %(levelname)s - %(message)s')  # Log format

        self.ik = IK(self.model, self.data)
        # self.viewer =  mujoco.viewer.launch_passive(
        #     self.model, 
        #     self.data, 
        #     key_callback=self.key_callback,
        #     show_left_ui=False, 
        #     show_right_ui=False,
        # ) 

        for i in range(self.model.ncam):
            print(f"Camera ID {i}: name = '{self.model.cam(i).name}'")
        # self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        # self.viewer.cam.fixedcamid = 0
        # self.viewer.sync()
        # self.geom_names = [
        #     mujoco.mj_id2name(
        #         self.model, 
        #         mujoco.mjtObj.mjOBJ_BODY, 
        #         i
        #     ) 
        #     for i in range(self.model.nbody)
        # ]
        # print(self.geom_names)
    
    def get_image(self):
        return self.camera.image

    def step(self, action):
        new_action = self.ik.calculate(action[0:6])
        self.data.ctrl[:7] = new_action
        self.data.ctrl[7] = action[6]
        logging.info(f"actions: {new_action}\r\n")
        # print(im)
        # print(new_action)
        # mujoco.mj_step(self.model, self.data)
        for i in range(100):
            mujoco.mj_step(self.model, self.data)
        # print(self.data.qpos)
        # cam = self.viewer.cam
        # azimuth = np.deg2rad(cam.azimuth)
        # elevation = np.deg2rad(cam.elevation)

        # R_yaw = np.array([
        #     [np.cos(azimuth), 0, np.sin(azimuth)],
        #     [0, 1, 0],
        #     [-np.sin(azimuth), 0, np.cos(azimuth)]
        # ])

        # # Rotate around the X-axis (horizontal axis) by elevation
        # R_pitch = np.array([
        #     [1, 0, 0],
        #     [0, np.cos(elevation), -np.sin(elevation)],
        #     [0, np.sin(elevation), np.cos(elevation)]
        # ])
        # R_camera = np.dot(R_pitch, R_yaw)
        # roll, pitch, yaw = rotation_matrix_to_euler_angles(R_camera)

        # x = cam.lookat[0] + cam.distance * np.cos(elevation) * np.sin(azimuth)
        # y = cam.lookat[1] + cam.distance * np.cos(elevation) * np.cos(azimuth)
        # z = cam.lookat[2] + cam.distance * np.sin(elevation)
        # camera_pos = np.array([x, y, z])
        # camera_lookat = cam.lookat
        # camera_mat = np.array(self.data.cam_xmat[1])
        # camera_mat = camera_mat.reshape((3, 3))
        # r = Rotation.from_matrix(camera_mat)
        # euler_angles = r.as_euler('xyz', degrees=True)
        # euler_angles = np.array([roll, pitch, yaw])
        # print("Camera position:", camera_pos, "Look at: ", camera_lookat)
        # self.viewer.sync()
        # time.sleep(0.01)
    
    def close(self):
        # self.viewer.close()
        pass

    def key_callback(self, keycode):
        key = chr(keycode)
        if key == ' ':
            self.paused = not self.paused
    
    