import mujoco
import mujoco.viewer
import time

class ArmEnv():
    def __init__(self):
        path = 'src/armx7/scene.xml'
        with open(path, 'r') as f:
            xml = f.read()

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        # self.viewer =  mujoco.viewer.launch_passive(
        #     self.model, 
        #     self.data, 
        #     # show_left_ui=False, 
        #     # show_right_ui=False,
        # ) 
        # self.viewer.sync()
    
    def step(self):
        mujoco.mj_step(self.model, self.data)
        # self.viewer.sync()
        time.sleep(0.01)
    
    def close(self):
        # self.viewer.close()
        pass