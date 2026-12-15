"""Quick visual controllers for repeated actions. The planner plays everything else."""
import re
from gga.protocol import Action
class Repeated:
    def __init__(self,controller):
        self.controller=controller
        self.selector=None
        self.failed=False
    def reset_game(self):
        self.controller.reset_game()
        self.failed=False
        self.selector=None
        self.kind=None
        self.tag=None
    def choose(self,obs):
        c=obs.info['controls'].lower()
        text=obs.info['description'].lower()+' '+c
        if 'space' in c and 'hold' in c and 'release' in c and re.search(r'\b(rise|fall|sink|dive|ascend|descend|fly up)\b',c):
            from sail_altitude import Altitude
            return 'flight',Altitude(True)
        if re.search(r'\b(lane|lanes|rhythm|columns)\b',text):
            from sail_lanes import Lanes,parse
            binding=parse(obs.info)
            if binding:return 'notes',Lanes(binding)
        if re.search('absorb|spread|fill|connected',text) and re.search('colo[u]?r|swatch',c):
            from sail_sites import Local
            parser=Local(obs.info,True)
            if parser.kind=='grow':return 'grow',parser
        if re.search(r'\b(space|spacebar)\b',c) and re.search(r'\b(taps?|presses|mash)\b',text) and re.search(r'as (fast|quickly|many)|repeatedly',text):
            return 'repeat',True
        return None,None
    def step(self,obs,tools):
        tag=obs.info['description'],obs.info['controls']
        if tag!=getattr(self,'tag',None) or obs.frame<=getattr(self,'frame',-1):
            self.selector=None
            self.failed=False
            self.tag=tag
            self.kind=None
            try:self.kind,self.selector=self.choose(obs)
            except (ImportError,TypeError,ValueError,RuntimeError):
                self.failed=True
        self.frame=obs.frame
        action=None
        if self.selector is not None and not self.failed:
            try:
                if self.kind=='flight':
                    action=self.selector.step(obs,tools)
                    if self.selector.missing>=16:self.failed=True
                elif self.kind=='repeat':
                    if obs.program_left_s>0:return Action('skip',{})
                    steps=[dict(duration_frames=1,keys=k,buttons=[])for _ in range(10)for k in (['Space'],[])]
                    action=Action('sequence',dict(steps=steps))
                else:
                    action=self.selector.step(obs)
            except Exception:
                self.failed=True
        if action is not None:return action
        return self.controller.step(obs,tools)
