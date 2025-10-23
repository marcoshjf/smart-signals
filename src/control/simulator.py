
import random, time
from .traffic_controller import TrafficController, Phase

def run_sim(duration_s=120):
    ctrl = TrafficController()
    for t in range(duration_s):
        prio_ns = prio_ew = 0.0
        if t % 15 == 0:
            if random.random() < 0.5: prio_ns = 0.85
            else:                      prio_ew = 0.85
        phase = ctrl.step(prio_ns, prio_ew)
        print(f"t={t:03d}s phase={phase.name} prioNS={prio_ns:.2f} prioEW={prio_ew:.2f}")
        time.sleep(0.05)

if __name__ == "__main__":
    run_sim()
