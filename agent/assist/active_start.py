"""Respect a brief that says play is already underway.

A slowly moving opening screen can look like a menu for several seconds.
Use the existing action policy immediately in this case. Ordinary menu
detection is still available for later screens and explicit start buttons.
"""
import re

LIVE=re.compile(r'\b(?:(?:the\s+)?(?:game(?:play)?|round|level|play|action|match)\s+(?:starts?|begins?|runs?)\s+(?:at once|right away|automatically|immediately|on its own|by itself|without (?:a )?(?:start|menu))|(?:you|game|play) (?:are|is) already (?:playing|running|in play)|no (?:start|title) (?:button|screen)|already in progress|starts? on load)\b',re.I)
MANUAL=re.compile(r'\b(?:press|click|tap|hit|select|choose|hold)\b[^.;\n]{0,57}?\b(?:play|start|begin|title screen|new game)\b',re.I)

def playing(info):
    controls=info.get('controls')or''
    text=controls+' '+(info.get('description')or'')
    if not LIVE.search(text):return False
    return not MANUAL.search(text)

def attach(e):
    name='StartStepAgent' if hasattr(e,'StartStepAgent')else'Agent'
    initial=getattr(e,name)
    class Immediate(initial):
        def _menu_state(self,obs,scene):
            result=super()._menu_state(obs,scene)
            if (self.on_menu and self.menu_now is self.opening and obs.elapsed_s<=e.PROBE_OPEN_S
                    and playing(obs.info or{})):
                self.on_menu=False
                reaction=getattr(self.gemma,'reaction',None)
                if reaction is not None:
                    stats=reaction.stats
                    stats['direct_live']=stats.get('direct_live',0)+1
            return result
    setattr(e,name,Immediate)
    e.play_start_name=name
