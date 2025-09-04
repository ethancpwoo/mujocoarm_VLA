import logging
import numpy as np
import mujoco
import mujoco.viewer

from src.inversekinematics.ik import IK
from src.sim.camera import Camera

class ArmEnv():
    def __init__(self, logging: bool = True, render: bool = False):
        """Initialize Arm Environment for VLA.

        Args:
        - render: boolean for viewer rendering.
        """
        path = 'src/armx7/scene.xml'
        with open(path, 'r') as f:
            xml = f.read()

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:7] = [0, 0.427, 0, 0.357, 0, -0.0109, 1.57]
        self.data.ctrl[:7] = [0, 0.427, 0, 0.357, 0, -0.0109, 1.57]
        self.logging = logging
        self.paused = False
        self.render = render
        args = {'cam_width': 480, 'cam_height': 480}
        self.camera = Camera(args, self.model, self.data, "cam")
        self.logging = logging.basicConfig(filename='app.log',  # File name to store logs
                    level=logging.DEBUG,  # Minimum level of logs to capture
                    format='%(asctime)s - %(levelname)s - %(message)s')  # Log format

        self.ik = IK(self.model, self.data)

        for i in range(self.model.ncam):
            print(f"Camera ID {i}: name = '{self.model.cam(i).name}'")

        if self.render:
            self.viewer = mujoco.viewer(

            )
            self.viewer.sync()
    
    def get_image(self) -> np.ndarray:
        """
        Get image of the current scene from camera.

        Returns:
                np.ndarray: image of scene from camera.
        """
        return self.camera.image

    def step(self, action : np.ndarray):
        """
        Step the environment and put action into the simulator.

        Args:
        - action: nparray of change in pose of the gripper from VLA.
        """
        new_action = self.ik.calculate(action)
        self.data.ctrl[:7] = new_action
        for i in range(100):
            mujoco.mj_step(self.model, self.data)
            if self.render:
                self.viewer.sync()
    
    def close(self):
        """
        Close the renderer if option.
        """
        if self.render:
            self.viewer.close()

    def key_callback(self, keycode):
        """
        Callback for viewer pause.
        """
        key = chr(keycode)
        if key == ' ':
            self.paused = not self.paused