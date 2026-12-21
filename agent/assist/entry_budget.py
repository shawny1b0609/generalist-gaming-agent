"""Limit repeated guesses at a start menu when the written instructions
already specify movement. Never alter the actions of a live controller."""
import re

def decide(text,choices):
    words=' '.join(text.lower().split())
    if not words:return None
    # A long animation or an explicit wait is meaningful, as are multi-step
    # setup prompts. Keep the original behaviour for those cases.
    if re.search(r'\b(wait|loading|load|countdown|intro|after \d+|then select|choose a mode|difficulty)\b',words):return None
    intro=re.search(r'\b(start\w*|begins?|play now|title screen|new game|main menu|to play)\b',words)
    if re.search(r'\b(?:starts?|begins?) (?:at once|immediately|automatically)\b',words):intro=None
    pointer=re.search(r'\b(click\w*|mouse|tap|drag\w*|swipe|touch|cursor)\b',words)
    direction=re.search(r'\b(arrows?|wasd|w a s d|direction keys)\b',words)
    action=re.search(r'\b(move\w*|steer\w*|fly|walk\w*|run\w*|throttle|drive|control\w*)\b',words)
    if direction and action and not intro and not pointer:
        return 0.
    if intro and not pointer and re.search(r'\b(?:press|hit|hold|use|enter|space|any key)\b',words):
        return max(3.,min(8.,1.6+.8*len(choices)))
    return None

def attach(e):
    name=getattr(e,'play_start_name',None) or ('StartStepAgent' if hasattr(e,'StartStepAgent')else'Agent')
    host=getattr(e,name)
    class Limit(host):
        def _menu_state(self,obs,scene):
            res=super()._menu_state(obs,scene)
            if not self.on_menu or self.opening is None or self.menu_now is not self.opening:
                self._handed_off=None
                return res
            if obs.elapsed_s>e.PROBE_OPEN_S:return res
            plan=decide((obs.info or {}).get('controls',''),getattr(self,'candidates',[]))
            if plan is None or obs.elapsed_s<plan:return res
            # Keep a genuine later menu available to the restart logic.
            if getattr(self,'_handed_off',None) is not self.opening:
                if self.worked is not None or self.menu_since>2.0:return res
            self._handed_off=self.opening
            self.on_menu=False
            reaction=getattr(self.gemma,'reaction',None)
            if reaction is not None:
                reaction.stats.setdefault('early_control',round(obs.elapsed_s,2))
                reaction.stats['opening_seconds']=plan
            return res
    setattr(e,name,Limit)
