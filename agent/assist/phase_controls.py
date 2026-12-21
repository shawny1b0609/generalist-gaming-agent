"""Distinguish an entry instruction from operating a vehicle or character.
Retain the original text whenever an action has more than one meaning.
"""
import re
import dataclasses
from .entry_control import automatic

END=re.compile(r'\b(?:restarts?|retr(?:y|ies)|replay|(?:play|try) again|press \w+ to [a-z]{2,10} again|rematch|after (?:a |the )?(?:crash|loss|death|defeat|game over|losing|dying)|if you (?:lose|die))\b',re.I)
BEGIN=re.compile(r'\b(?:start|begin|on (?:the )?(?:menu|title screen)|play (?:now|button|to start)|(?:click|tap|select) (?:the )?play\b(?! (?:field|area)))\b',re.I)
MEANS=re.compile(r'\b(?:move\w*|steer\w*|defend|drag\w*|aim\w*|shoot\w*|collect\w*|hit|attack\w*|accelerate|accelerator|speed\w*|fire\w*|avoid\w*|jump\w*|turn\w*|climb\w*|shift\w*|fly\w*|dive\w*|slide\w*|throw\w*|during (?:the )?(?:game|play)|in play)\b',re.I)
FORM=re.compile(r'\b(?:press|use|hit|tap)\s+(?:the )?(space(?:bar)?|enter|return)\b.{0,22}\b(?:start|begin|play)\b',re.I)
@dataclasses.dataclass(frozen=True)
class Phases:
    open_label:str
    open_key:str
    movement:str
    retries:str

def split(info):
    text=info.get('controls','')
    clauses=re.split(r'[.;!\n]|,\s*(?:and )?(?=(?:then|click|press|use|after|move|hold|steer)\b)|\bthen\b',text,flags=re.I)
    caption=key=''
    actions=[];end=[]
    for raw in clauses:
        s=raw.strip()
        if not s:continue
        begin=BEGIN.search(s)
        end_match=END.search(s)
        opener=re.search(r'\b(?:start|begin|title|launch|play(?! again))\b',s,re.I)
        if end_match and (not opener or end_match.start()<=opener.start()):
            end.append(s)
            if not MEANS.search(s):continue
        if begin:
            c=automatic(dict(controls=s))
            if c and not caption and (not end_match or (opener and opener.start()<end_match.start())):caption=c
            k=FORM.search(s)
            if k and not key:key='Space'if k[1].lower().startswith('space')else 'Enter'
            if not MEANS.search(s) and (c or k):continue
        actions.append(s)
    return Phases(caption,key,'. '.join(actions),'. '.join(end))
