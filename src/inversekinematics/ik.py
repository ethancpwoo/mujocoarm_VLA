import numpy as np

class IK:
    def __init__(self, model, data):
        """Initialize Inverse Kinematic instance.

        Args:
        - model: Mujoco model.
        - data: Mujoco data.
        """
        self.model = model
        self.data = data
    
    def jacobian(self, actuator_angles) -> np.ndarray:
        """
        Get the Jacobian of actuator w.r.t gripper pose.

        Returns:
                np.ndarray: Jacobian matrix
        """
        self.J = np.zeros((6, 7))
        pe = self.data.xpos[9]
        for i in range(len(actuator_angles)):
            zi = self.data.xaxis[i]
            pi = self.data.xanchor[i]
            self.J[:3, i] = np.cross(zi, pe - pi)
            self.J[3:, i] = zi
        return self.J
    
    def damped_inverse(self, lam=1e-3) -> np.ndarray:
        """
        Get the damped inverse of a matrix. Helps with non-square matricies.

        Returns:
                np.ndarray: Damped inverse matrix.
        """
        JT = self.J.T
        JJt = self.J @ JT
        return JT @ np.linalg.inv(JJt + (lam**2) * np.eye(self.J.shape[0]))

    def calculate(self, delta_x) -> np.ndarray:
        """
        Calculate the delta in actuators angles. 

        Returns:
                np.ndarray: new actuator angles.
        """
        actuator_angles = self.data.qpos[0:7]
        J = self.jacobian(actuator_angles)
        Jhash = self.damped_inverse()
        dtheta = Jhash @ delta_x
        return actuator_angles + dtheta

