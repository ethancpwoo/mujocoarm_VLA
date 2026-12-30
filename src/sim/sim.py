import gymnasium as gym
import logging
from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer
from gymnasium import spaces

from src.inversekinematics.ik import IK
from src.sim.camera import Camera

class ArmEnv(gym.Env):

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, args : dict):
        """Initialize Arm Environment for VLA.

        Args:
        - render: boolean for viewer rendering.
        """
        path = 'src/armx7/scene.xml'
        with open(path, 'r') as f:
            xml = f.read()

        self.cam_width = args.get("size", 480)
        self.cam_height = self.cam_width
        self.action_space = spaces.Box(low=-np.inf, high=np.inf, shape=(7,))
        self.observation_space = spaces.Box(
            low=0, high=255, dtype=np.uint8,
            shape=(self.cam_height, self.cam_width, 3))

        self.num_dof = 7
        self.sample_hz = 5
        self.timestep = 0.002
        self.iters = round(1 / (self.sample_hz * self.timestep))

        self.model = mujoco.MjModel.from_xml_string(xml)
        if args.get("fast_camera"):
            self.model.vis.quality.offsamples = 0
            self.model.vis.quality.shadowsize = 256
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:self.num_dof] = [0, 0.427, 0, 0.357, 0, -0.0109, 1.57]
        self.data.ctrl[:self.num_dof] = [0, 0.427, 0, 0.357, 0, -0.0109, 1.57]
        mujoco.mj_forward(self.model, self.data)
        self.paused = False
        self.logging = args['logging']
        self.render = args['render']
        self._home = self.data.qpos.copy()
        self.camera = None
        if args.get("camera", True):
            self.camera = Camera(dict(args, cam_width=self.cam_width, cam_height=self.cam_height),
                                 self.model, self.data, "cam")

        if self.logging:
            Path("data/log").mkdir(parents=True, exist_ok=True)
            logging.basicConfig(filename='data/log/app.log',
                        level=logging.DEBUG,
                        format='%(asctime)s - %(levelname)s - %(message)s')

        self.ik = IK(self.model, self.data)

        for i in range(self.model.ncam):
            print(f"Camera ID {i}: name = '{self.model.cam(i).name}'")

        if self.render:
            self.viewer =  mujoco.viewer.launch_passive(
                self.model, 
                self.data, 
                key_callback=self.key_callback, 
                show_left_ui=False, 
                show_right_ui=False,
            ) 
            self.viewer.sync()
    
    def reset_cube(self, xy):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._home
        self.data.ctrl[:7] = self._home[:7]
        joint = self.model.body("cube").jntadr[0]
        address = self.model.jnt_qposadr[joint]
        self.data.qpos[address:address+2] = xy
        mujoco.mj_forward(self.model, self.data)

    def get_image(self) -> np.ndarray:
        """
        Get image of the current scene from camera.

        Returns:
                np.ndarray: image of scene from camera.
        """
        return self.camera.image

    def _get_info(self):
        """Get current information."""

        contacts = []
        for i in range(self.data.ncon):
            forces = np.zeros(6)
            contact = self.data.contact[i]
            geom1_id = contact.geom[0]
            geom2_id = contact.geom[1]
            mujoco.mj_contactForce(self.model, self.data, i, forces)
            contact = {
                "geom1": self.model.geom(geom1_id).name or int(geom1_id),
                "geom2": self.model.geom(geom2_id).name or int(geom2_id),
                "forces": forces,
            }
            contacts.append(contact)

        return {
            "contacts": contacts,
        }

    def step(self, action : np.ndarray):
        """
        Step the environment and put action into the simulator.

        Args:
        - action: nparray of change in pose of the gripper from VLA.
        """
        # BridgeData represents gripper openness separately from the pose delta.
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected six pose deltas and one gripper value")
        new_action = self.ik.calculate(action[:6])
        self.data.ctrl[7] = 255 * (1 - np.clip(action[6], 0, 1))
        self.data.ctrl[:7] = new_action
        if not (self.logging or self.render):
            mujoco.mj_step(self.model, self.data, nstep=self.iters)
            mujoco.mj_forward(self.model, self.data)
            return
        for i in range(self.iters):
            mujoco.mj_step(self.model, self.data)
            if self.logging:
                logging.info(f"action: {new_action} \r\n")
                logging.info(f"results: {self._get_info()} \r\n")
            if self.render:
                self.viewer.sync()
        mujoco.mj_forward(self.model, self.data)
    
    def close(self):
        """
        Close the renderer if option.
        """
        if self.render:
            self.viewer.close()
        if self.camera is not None:
            self.camera.close()

    def key_callback(self, keycode):
        """
        Callback for viewer pause.
        """
        key = chr(keycode)
        if key == ' ':
            self.paused = not self.paused
