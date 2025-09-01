from src.sim.sim import ArmEnv

def run():
    env = ArmEnv()
    for i in range(10000):
        env.step()
    env.close()
