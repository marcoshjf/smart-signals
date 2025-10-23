
from enum import Enum
import time

class Phase(Enum):
    NS_GREEN=1; NS_YELLOW=2; ALL_RED_1=3; EW_GREEN=4; EW_YELLOW=5; ALL_RED_2=6

class TrafficController:
    def __init__(self):
        self.phase = Phase.NS_GREEN; self.t0 = time.time()
        self.t_min_green = 12; self.t_yellow = 3; self.t_all_red = 1; self.t_max_green = 45

    def _elapsed(self): return time.time() - self.t0
    def _switch(self, new_phase): self.phase = new_phase; self.t0 = time.time()

    def step(self, prio_ns: float, prio_ew: float):
        if self.phase == Phase.NS_GREEN:
            if self._elapsed() >= self.t_min_green:
                if prio_ew > 0.7 and self._elapsed() >= 8: self._switch(Phase.NS_YELLOW)
                elif self._elapsed() >= self.t_max_green:   self._switch(Phase.NS_YELLOW)

        elif self.phase == Phase.NS_YELLOW and self._elapsed() >= self.t_yellow:
            self._switch(Phase.ALL_RED_1)

        elif self.phase == Phase.ALL_RED_1 and self._elapsed() >= self.t_all_red:
            self._switch(Phase.EW_GREEN)

        elif self.phase == Phase.EW_GREEN:
            if self._elapsed() >= self.t_min_green:
                if prio_ns > 0.7 and self._elapsed() >= 8: self._switch(Phase.EW_YELLOW)
                elif self._elapsed() >= self.t_max_green:   self._switch(Phase.EW_YELLOW)

        elif self.phase == Phase.EW_YELLOW and self._elapsed() >= self.t_yellow:
            self._switch(Phase.ALL_RED_2)

        elif self.phase == Phase.ALL_RED_2 and self._elapsed() >= self.t_all_red:
            self._switch(Phase.NS_GREEN)

        return self.phase
