"""Ground one visible player and families of portable objects and hazards.
Only the objective, controls and a numbered sheet are sent to the visual reader.
"""
import json,re
import cv2
from PIL import Image
from .scene_parts import pixels,atlas
SYSTEM="Match familiar icons and actors to their roles in THIS game. Reply with the requested short JSON only."
LABELS=('player','take','avoid','return','supply','aim')
def task(info,n):
    return ('Objective: '+info['description']+'\nControls: '+info['controls']+
        '\nThe upper picture is the current playfield. The '+str(n)+
        ' numbered examples below it are enlarged from the SAME image. A sample refers to the actor or item at its CENTER. '
        'Identify our player (one number, 0 when absent). For every other role return ALL matching numbers as an array. '
        'Use [] when none. Distinguish things to collect for points (take), things dangerous to touch (avoid), '
        'the place where goods must be delivered (return), survival aids such as health or fuel (supply), '
        'and targets to shoot (aim). Only assign aim if we have a shooting control. Omit HUD, text and scenery. '
        'Use roles appropriate for this objective. Ignore sample numbers outside 1 to '+str(n)+'. '
        'Format {"player":0,"take":[],"avoid":[],"return":[],"supply":[],"aim":[]}')

def parse(text,n):
    for s in re.findall(r'\{[^{}]{8,512}\}',str(text)):
        try:q=json.loads(s)
        except (TypeError,ValueError):continue
        if type(q)is not dict:continue
        me=q.get('player')
        if type(me)is not int or not 0<=me<=n:continue
        result=dict(player=me)
        for k in LABELS[1:]:
            v=q.get(k,[])
            if type(v)is int:v=[v]
            if type(v)is not list:continue
            result[k]=sorted({x for x in v if type(x)is int and 1<=x<=n and x!=me})
        # When an object is both safe to collect and lethal on contact, do
        # not chase it until its effect has been independently checked.
        if not all(k in result for k in LABELS):continue
        for k in ('take','supply','return'):
            result[k]=[x for x in result[k]if x not in result['avoid']]
        return result
    return {}

def card(jpeg):
    sheet,items=atlas(pixels(jpeg))
    if not items:return None,[]
    return Image.fromarray(cv2.cvtColor(sheet,cv2.COLOR_BGR2RGB)),items

def ask(manager,info,jpeg):
    image,items=card(jpeg)
    if not items:return {},[]
    msg=manager.generate(SYSTEM,[image],task(info,len(items)),'',108,'objects')
    return parse(msg,len(items)),items
