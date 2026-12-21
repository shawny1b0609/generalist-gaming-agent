"""Distinguish a click on a moving object from aiming a projectile,
pressing anywhere to change state, and revealing something before capture.
The first button is independent of later game controls.
"""
import re
from .click_route import norm,button

def title_control(text):
    # Extract only a label stated in an entry instruction. A title-cased
    # phrase by itself is not enough to warrant pressing the visible button.
    t=re.split(r'[.!;,\n]',text,1)[0].strip()
    m=re.fullmatch(r'(?:click|tap|press)(?: on)?(?: the)? ["“]?([a-z][a-z -]{0,36}?)["”]?(?: button)?(?: to (?:play|begin|start|launch|continue))?',t,re.I)
    if not m:return
    w=norm(m[1])
    if not w or len(w.split())>4 or w.split()[0]in {'a','an','the','your','any','anywhere','mouse','to'}:return
    if w in ('play','start','go','launch','begin','play now','start game'):return w
    if re.search(r'\b(?:play|begin|start|launch|continue)$',t,re.I):return w
    if w.startswith(('start ','play ','launch ','begin ','enter ')):return w

def job(info):
    c=info.get('controls','').lower()
    d=info.get('description','').lower()
    if not re.search(r'\b(click|tap|touch)\b',c):return
    if re.search(r'\b(press space|enter to|drag|shoot at|anywhere|aim with|aim the|arrows?|wasd|upgrade|place|build|hold|rotate|swipe|jump|keyboard|right[ -]click|double[ -]click)\b',c):return
    fields=[s.strip()for s in re.split(r'[.;\n]',c)]
    targets=[s for s in fields if re.search(r'\b(?:tap|click|touch)(?: on)? (?:a|an|the|each|any) (?!menu|button|start|screen|playfield|canvas|mode)\w+',s)]
    if not targets:return
    if re.search(r'\b(?:inventory|buy|match|colour shown|color shown|only the|hazards?|bombs?|penalty|wrong|avoid|friendly|order|choose|turns?|cards?|puzzle|cooldown|lane|swap|guess|pairs?|squares?|buttons?)\b',d+' '+c):return
    if not re.search(r'\b(?:hits?|hitting|catch|collect|squash|attack|pop|strike|destroy|zaps?|defend|protect|shoot|shot|eliminate|stop|capture|trap)\b',d+' '+' '.join(targets)):return
    if re.search(r'\b(?:beam|light|lightning|flashlight|reveal|uncover|hidden|darkness)\b',d+' '+c) and re.search(r'\b(?:move|point|sweep|hover)\b',c):
        return 'reveal'
    if not re.search(r'\b(?:pop|floats?|flies|approach\w*|before|quick|disappear|escape|moving|falling|incoming)\b',d+' '+c):return
    if re.search(r'\b(?:miss|accuracy|misses|accurate)\b',d+' '+c):return 'precision'
    if re.search(r'\b(?:defend|protect|prevent|reach|defense|approaching|incoming)\b',d):return 'guard'
    return 'direct'

def find_entry(rows,info):
    k=title_control(info.get('controls',''))
    if not k:return
    return button(rows,k)
