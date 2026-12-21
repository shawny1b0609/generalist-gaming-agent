"""Query only the roles required by a pickup objective.
Use the same actor as the reference for every other role, and give the
reader the option of identifying nothing when the body is not visible.
"""
from .role_lists import card,SYSTEM,parse,task
import re,json
from .bring_back import specification

def identity(info,n):
    return (info['description']+'\n'+info['controls']+
        '\nChoose only the player that we control from the '+str(n)+
        ' numbered enlarged samples below the game screenshot. Find our character or vehicle, not another actor. '
        'Never choose a HUD number or part of the scenery. If none shows our character select 0. '
        'Return one JSON object of the form {"player":0} with your chosen number.')

def assignment(info,n,me,spec):
    home='delivery destination' if spec['home']=='point'else 'not used (always [])'
    if spec['home']=='upper':
        home='not used (always []). We already know how to return to the surface'
    return (info['description']+'\n'+info['controls']+'\n'
        'The numbered squares below the screenshot show '+str(n)+' enlarged samples of visible objects. '
        'The player we control is '+str(me)+'. For each role list ALL the matching numbers. '
        'take = point items we can collect directly, even if they must be delivered later. '
        'avoid = dangerous things that can hurt us on contact. '
        'supply = things that restore health, time, air or other resources, separate from point items. '
        'return = '+home+'. Ignore text, scenery, scores and decoration. Use [] if absent. '
        'Answer only with a compact JSON object {"take":[],"avoid":[],"supply":[],"return":[]}.')

def index_of(raw,n):
    m=re.search(r'["\x27]?player["\x27]?\s*:\s*(\d+)',str(raw),re.I)
    return int(m[1]) if m and 0<=int(m[1])<=n else 0

def combine(raw,n,me):
    for hit in re.findall(r'\{[^{}]{5,422}\}',str(raw)):
        try:obj=json.loads(hit)
        except ValueError:continue
        if isinstance(obj,dict):
            obj['player']=me
            return parse(json.dumps(obj),n)
    return {}

def read(manager,info,jpeg,mode='pieces',controlled=0):
    spec=specification(info)
    image,items=card(jpeg)
    if not items or spec is None:return {},[]
    n=len(items)
    def answer(text,n):
        return manager.generate(SYSTEM,[image],text,'',n,'objects')
    if 1<=controlled<=n:
        prompt=assignment(info,n,controlled,spec)
        proof=('Confirmed by keyboard movement: the object in example '+str(controlled)+
            ' is our controlled player. Assign the OTHER objects their roles. ')
        labels=combine(answer(proof+prompt,107),n,controlled)
    elif mode=='batch':
        labels=parse(answer(task(info,n),108),n)
    else:
        me=index_of(answer(identity(info,n),20),n)
        if not me:return {},items
        text=answer(assignment(info,n,me,spec),97)
        labels=combine(text,n,me)
    if not labels.get('player') or not labels.get('take'):return {},items
    if spec['home']=='point' and not labels.get('return'):return {},items
    if spec['home']!='point':labels['return']=[]
    return labels,items
