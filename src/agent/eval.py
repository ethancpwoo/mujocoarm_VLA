from src.sim.sim import ArmEnv

def run():
    env = ArmEnv()
    action = [0, 0, 0, 0.1, 0, 0]
    for i in range(1000):
        env.step(action)
    env.close()
