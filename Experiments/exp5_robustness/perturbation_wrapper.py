"""Steering-only AFTER-planning actuation; private matched random stream."""
from collections import deque
import numpy as np

class ControlPerturbationWrapper:
    def __init__(self,kind='nominal',severity=0.,*,scenario_seed,test_seed,noise_repeat_seed=1):
        if kind not in ('nominal','gain','noise','delay'):raise ValueError('Unknown actuation perturbation')
        if not np.isfinite(severity) or severity<0:raise ValueError('Invalid severity')
        if kind=='gain' and severity>1:raise ValueError('Gain loss outside [0,1]')
        if kind=='delay' and int(severity)!=severity:raise ValueError('Delay must use integer control steps')
        self.kind,self.severity=kind,float(severity)
        self.seed=(int(scenario_seed),int(test_seed),int(noise_repeat_seed))
        self.reset()

    def reset(self):
        self.generator=np.random.default_rng(np.random.SeedSequence(self.seed))
        self.queue=deque([0.]*int(self.severity))

    def apply(self,command):
        u=np.asarray(command,dtype=np.float32).copy()
        if u.shape!=(2,) or not np.isfinite(u).all() or (np.abs(u)>1).any():raise ValueError('Command outside native action bounds')
        raw=float(u[0]);sample=None
        # Severity zero is an exact no-op and consumes no random samples.
        if self.severity:
            if self.kind=='gain':raw*=1-self.severity
            elif self.kind=='noise':sample=float(self.generator.standard_normal());raw+=self.severity*sample
            elif self.kind=='delay':self.queue.append(raw);raw=self.queue.popleft()
        u[0]=np.clip(raw,-1,1)
        return u,dict(kind=self.kind,severity=self.severity,noise_repeat_seed=self.seed[2],standard_normal_sample=sample,
            perturbation=float(u[0]-command[0]),saturated=bool(raw!=float(np.clip(raw,-1,1))),
            delay_initialization='neutral steering FIFO; longitudinal unchanged')
