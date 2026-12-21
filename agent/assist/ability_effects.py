"""Read a secondary action together with its meaning and its explicit time constraint.
This list is independent of the fixed-width policy action tensor.
"""
from dataclasses import dataclass
import re
ACTION = re.compile(r'\b(push(?:es)?\b.{0,30}\b(?:away|back)|knock(?:s)?[- ]?(?:back|away)|repel\w*|send\w*\b.{0,30}\bback|stun\w*|freeze\w*|slow\w*|shield\w*|dash\w*|heal\w*|reload\w*)\b',re.I)
MANAGEMENT = re.compile(r'\b(?:settings?|mute|music|upgrades?|buy|shop|menu|start|restart|reset|retry|pause|quit|exit|title screen|game over|respawn|disabled|not|never|don.t|no effect|nothing|unavailable|avoid pressing)\b',re.I)
BUTTON = re.compile(r'\b(?:[A-Z0-9]|(?i:backspace|enter|space(?:bar)?|shift|tab|control|ctrl))\b')
@dataclass(frozen=True)
class Binding:
    key:str
    effect:str
    excerpt:str
    cooldown:float
    hold:bool
def identify(info):
    from .bindings import listed_keys,listed_name
    raw=info.get('controls','')
    permitted=listed_keys(raw)
    found=[]
    for sentence in re.split(r'(?<!\d)[.!\n]|[;]|(?<=\d)\.(?!\d)',raw):
        if MANAGEMENT.search(sentence):continue
        if re.search(r'\b(?:while|after|when|if|before|during|once|only|unless|together)\b',sentence,re.I):continue
        for clause in re.split(r',\s+(?=(?:(?:press|tap|hold)\s+)?[A-Z])',sentence):
            match=ACTION.search(clause)
            if not match:continue
            label=match[1].lower()
            codes=[q[0]for q in BUTTON.finditer(clause)if not (q[0].isdigit() and re.search(r'^\s*(?:s\b|sec|ms\b|second|times?\b|steps?\b)',clause[q.end():],re.I))]
            if len(codes)!=1:continue
            name=codes[0]
            key=name.lower() if len(name)==1 else {'spacebar':'Space','ctrl':'Control'}.get(name.lower(),name.title())
            if listed_name(key)not in permitted:continue
            if key=='a'and not re.search(r'\b(?:press|tap|use|hit|hold) A\b|\bA (?:to |key|uses|activates)',clause):continue
            delay=re.search(r'\b(\d+(?:\.\d+)?)\s*(ms|s|sec(?:onds?)?)\b',clause,re.I)
            cd=float(delay[1])*(.001 if delay[2].lower()=='ms'else 1) if delay and re.search(r'cool[- ]?down|every|recharge',clause,re.I) else 0.
            role=next((v for token,v in [('stun','stop'),('freez','stop'),('slow','slow'),('shield','shield'),('dash','dash'),('heal','heal'),('reload','reload')]if label.startswith(token)),'repel')
            found.append(Binding(key,role,clause.strip(),cd,bool(re.search(r'\bhold',clause,re.I))))
    return found
