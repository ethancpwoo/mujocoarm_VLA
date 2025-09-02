import numpy as np

class IK:
    def __init__(self, model, data):
        self.model = model
        self.data = data
    
    def jacobian(self, actuator_angles):
        self.J = np.zeros((6, 7))
        pe = self.data.xpos[9]
        for i in range(len(actuator_angles)):
            zi = self.data.xaxis[i]
            pi = self.data.xanchor[i]
            self.J[:3, i] = np.cross(zi, pe - pi)
            self.J[3:, i] = zi
        return self.J
    
    def damped_inverse(self, lam=1e-3):
        JT = self.J.T
        JJt = self.J @ JT
        return JT @ np.linalg.inv(JJt + (lam**2) * np.eye(self.J.shape[0]))

    #Gradient Descent pseudocode implementation
    def calculate(self, delta_x):
        actuator_angles = self.data.qpos[0:7]
        """Calculate the desire joints angles for goal"""
        J = self.jacobian(actuator_angles)
        Jhash = self.damped_inverse()
        dtheta = Jhash @ delta_x
        return actuator_angles + dtheta

