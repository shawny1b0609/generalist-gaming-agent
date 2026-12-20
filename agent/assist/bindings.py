"""Reconcile the key evidence from Tern with in-play roles before choosing actions.
This is an inference adapter. Only the game brief is used to construct the table.
"""
import re
from dataclasses import replace
from .contract import read_book,has,clauses,assigned,without_keys,HOLD
from .briefing import decode,ARROWS
from .release_keylist import listed_keys,listed_name

DIRECTIONS=('left','right','down','up')
FRONT=r'\b(?:press|tap|hit|use|with|the|key|keys|hold)\b'
MOTION=r'\b(?:turn|hop|walk|move|steer|rotate|slide|run|switch lanes|climb|moves|take a step|fly)\b'
ACTION=r'\b(?:jump|duck|shoot|attack|cast|fire|bounce|dive|dash|strike|hop|defend|accelerate|speed up|speeds up|reverse|explode|drop|boost|change|upgrade|release|swap|switch|toggle|steer|brake)(?:s|ing)?\b'
EXCLUDE=r'\b(?:music|sound|audio|pause|mute|setting|help|menu|credits|not used|disabled|do nothing)(?:s|d)?\b'
def assigned_effects(name,text):
    parts=clauses(text)
    if len(name)==1:
        # In "click a mode, A accelerates", the article is not the key A.
        return [p for p in parts if re.search(r'\b'+re.escape(name.upper())+r'\b',p)]
    return [p for p in parts if assigned(p,name)]
def axis_uses(name,controls):
    if name is None:return False
    return listed_name(name) in listed_keys(controls)
def supported(controls,proposed):
    return set(listed_keys(controls)).issuperset(listed_name(k) for k in proposed)
NEGATED=r'\b(?:do(?:es)? nothing|(?:are |is )?not used|(?:are |is )?disabled|(?:have|has) no effect|(?:can(?:no|.?)t|do not) (?:be used|work))\b'
def valid_clauses(controls):
    # Keep positive parts of the same sentence. Do not disable a game action
    # on the strength of a negated rule for an unrelated control.
    sections=re.split(r'(?<=[.!?;])\s+|[()]|\s*,\s*(?:but |while )|\bbut\b',controls)
    blocked,allowed=set(),set()
    clear=controls
    for part in sections:
        if not part.strip(' \t.;'):continue
        if has(NEGATED,part):
            blocked.update(listed_keys(part))
            clear=clear.replace(part,' ')
        else:
            allowed.update(listed_keys(part))
    return clear,blocked-allowed
def alias(k,controls):
    if len(k)!=1 or k.lower() not in 'wasd':return False
    movement=dict(w='up',s='down',a='left',d='right')[k.lower()]
    pair=r'\b'+k+r'\s*(?:or|/)\s*(?:the )?'+movement+r'(?: arrow| key)\b'
    if has(pair,controls):return True
    for letters,axes in [('ad','left|right'),('ws','up|down')]:
        if k not in letters:continue
        aa,bb=axes.split('|')
        alts=r'(?:and|or|/)'
        named=r'\b'+letters[0]+r'\s*'+alts+r'\s*'+letters[1]+r'\b'
        arrows=r'\b'+aa+r'\s*'+alts+r'\s*'+bb+r'\b'
        if has(named,controls) and has(arrows,controls) and has(r'\bor\b',controls):return True
    return False
def alternative_directions(text,physical):
    """Translate an already-held equivalent key to the chosen in-game binding.
    Do not make a new key available, and never merge controls for two players.
    """
    if not has(r'\bor\b|/',text) or has(r'\b(?:p[12]|player\s*(?:1|2|one|two)|two players|separately)\b',text):return {}
    out={}
    group=r'(?:wasd|w\s*[,/]\s*a\s*[,/]\s*s\s*[,/]\s*d)'
    arrows=r'(?:the )?(?:four )?arrow(?: keys|s)'
    gap=r'\s*\(?\s*(?:or|/)\s*'
    all_four=has(r'\b(?:'+arrows+gap+group+'|'+group+gap+arrows+r')\b',text)
    for i,(letter,key) in enumerate(zip('adsw',ARROWS)):
        direction=physical['direction'][i]
        if direction not in (letter,key):continue
        reverse=r'\b(?:the )?'+DIRECTIONS[i]+r'\s+arrow(?: key)?'+gap+letter+r'\b'
        if all_four or alias(letter,text) or has(reverse,text):
            out[letter if direction==key else key]=direction
    return out

def evidence(info):
    controls,blocked=valid_clauses(info['controls'])
    # "Clicking" and "clicked" refer to the same physical device as "click".
    controls=re.sub(r'\bclick(?:s|ing|ed)\b','click',controls,flags=re.I)
    try:
        base=read_book(dict(info,controls=controls))
    except ValueError as ex:
        if not str(ex).startswith('too many function keys'):raise
        # Avoid charging an explicit alias for a direction twice against the button budget.
        short=controls
        for pair,names in (('W/S','up/down'),('A/D','left/right')):
            duplicate=r'\b'+pair.replace('/',r'\s*/\s*')+r'\s+or\s+(?:the\s+)?(?='+names.replace('/',r'\s*/\s*')+r'\s+arrows?\b)'
            short=re.sub(duplicate,'',short,flags=re.I)
        if short==controls:raise
        base=read_book(dict(info,controls=short))
    mentioned=listed_keys(controls)-blocked
    # Prevent English articles in the menu from inheriting a physical action later in the text.
    if len(base.begin)==1 and not any(has(r'\b(?:begin|start|play|launch)\b',q)for q in assigned_effects(base.begin,controls)):
        begin='click' if any(has(r'\bclick\b',q)and has(r'\b(?:begin|start|play|launch)\b',q)for q in clauses(controls))else ''
        base=replace(base,begin=begin)
    physical=dict(base.physical)
    mask=base.active['mask'].copy()
    special=list(physical['special'])
    direction=list(physical['direction'])
    desc=base.effects
    if not any(direction) and has(MOTION,controls) and not has(r'\b(?:mouse|pointer|keyboard disabled)\b',controls):
        if any(arrow.lower() in mentioned for arrow in ARROWS):
            direction=list(ARROWS)
            for i in range(9):
                mask[i]=int(not base.discrete or i in (4,1,3,5,7))
    physical['direction']=direction
    if not base.retry and base.begin and has(r'\b(?:again |replay )?after (?:a )?(?:game over|crash)\b',controls) and has(r'\b(?:again|replay)\b',controls):
        base=replace(base,retry=base.begin)
    # A named pair of arrows need not include the perpendicular pair.
    for i in range(9):
        if i==4:continue
        keys=decode(physical,i)
        if not keys or len(keys)>base.max_keys or not mentioned.issuperset(listed_name(k)for k in keys):mask[i]=0
    valid_dir={i for i in range(9)if mask[i]}
    direction_text=''
    if valid_dir=={1,4,7}:direction_text='Move left or right only'
    if valid_dir=={3,4,5}:direction_text='Move up or down only'
    if direction_text:
        desc=re.sub(r'^Move (?:one step )?in (?:four|eight) directions',direction_text,desc)
        if direction_text not in desc:desc=direction_text+'. '+desc
    held=set(base.held_functions)
    for i,k in enumerate(special):
        index=i+9
        tied=assigned_effects(k,controls)
        if listed_name(k) not in mentioned or (tied and all(has(EXCLUDE,s) for s in tied)) or (alias(k,controls) and any(direction)):
            mask[index]=0
            held.discard(index)
            continue
        # A key can start the game and still have a role during play.
        play=[s for s in tied if has(ACTION,s)and not has(EXCLUDE,s)
              and has(r'\b(?:during play|in play|during the game|only control|also|and to|to jump|to fire|to shoot)\b',s)]
        if play and base.max_keys:
            mask[index]=1
            new=without_keys(play[0],physical)
            if new and not has(ACTION,desc):desc=desc.rstrip('.')+'. '+new
            if any(has(HOLD,s)for s in play):held.add(index)
        elif mask[index] and len(k)==1:
            same_bind=has(r'\b[a-z]\s*(?:or|/)\s*(?:the )?(?:right|left|up|down) arrow\b',controls)
            if same_bind and k.lower() in 'wasd' and any(direction) and all(not has(ACTION,s) for s in tied):
                mask[index]=0
    held.intersection_update(i for i in range(9,15) if mask[i])
    physical['equivalent']=alternative_directions(controls,physical)
    active=dict(physical,mask=mask,mouse=base.active['mouse'].copy())
    if base.pointer and has(r'\bpress\b[^.;]{0,64}\brelease\b',controls)and not has(r'\b(?:keys?|space|right mouse)\b',controls):
        active['mouse'][1]=1
        base=replace(base,held_buttons=tuple(sorted(set(base.held_buttons)|{1})))
    if base.begin and base.begin!='click' and not axis_uses(base.begin,controls):
        base=replace(base,begin='')
    if base.retry and base.retry!='click' and not axis_uses(base.retry,controls):
        base=replace(base,retry='')
    # No current-game name, title, score or other hidden information enters the adapter.
    return replace(base,physical=physical,active=active,effects=desc,held_functions=tuple(sorted(held)))
