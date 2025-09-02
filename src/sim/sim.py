import mujoco
import mujoco.viewer
import time

from src.inversekinematics.ik import IK

class ArmEnv():
    def __init__(self):
        path = 'src/armx7/scene.xml'
        with open(path, 'r') as f:
            xml = f.read()

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.ik = IK(self.model, self.data)
        self.viewer =  mujoco.viewer.launch_passive(
            self.model, 
            self.data, 
            # show_left_ui=False, 
            # show_right_ui=False,
        ) 
        self.viewer.sync()
        self.geom_names = [
            mujoco.mj_id2name(
                self.model, 
                mujoco.mjtObj.mjOBJ_BODY, 
                i
            ) 
            for i in range(self.model.nbody)
        ]
        print(self.geom_names)
    
    def step(self, action):
        # self.data.ctrl = action
        new_action = self.ik.calculate(action)
        self.data.ctrl[:7] = new_action
        mujoco.mj_step(self.model, self.data)
        # print(self.data.qpos)
        self.viewer.sync()
        time.sleep(0.01)
    
    def close(self):
        self.viewer.close()
        pass