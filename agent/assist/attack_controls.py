"""Read explicitly advertised directions, fire and on-screen tutorial actions.
The screen can explain a stated key but can never extend our input vocabulary.
"""
import re
from .control_language import vocabulary
from gga.protocol import Action

def describe(info):
    controls=info.get('controls','')
    theme=info.get('description','')
    if not re.search(r"\b(?:shooter|shoot.?['’]?em.?up|shoot\s+down|destroy\s+(?:the\s+)?enemy\s+ships)\b",theme,re.I):return
    if not re.search(r'\b(?:ship|ships|alien|invaders?|space|starfighter|plane|aircraft)\b',theme+' '+controls,re.I):return
    if re.search(r'\b(?:aim|steer|tilt|rotate|target with|turn left|cursor|mouse|drag|click on|3D|FPS)\b',controls,re.I):return
    if not re.search(r'\b(?:arrow keys|arrows)\s+(?:to\s+)?move',controls,re.I):return
    if re.search(r'\b(?:left and right|left or right)\b',controls,re.I):return
    keys=set(vocabulary(controls))
    moves=['Arrow'+v for v in ('Left','Right','Up','Down')]
    if not set(moves).issubset(keys):return
    auto=bool(re.search(r'\b(?:fires?|shoots?)\s+(?:by itself|automatically|on its own)\b',controls,re.I))
    fire=[]
    for m in re.finditer(r'\b([A-Z](?:\s*(?:or|,|/)\s*[A-Z])*)\s+(?:to )?(?:[Ff]ires?|[Ss]hoots?)\b',controls):
        fire.extend(x.lower()for x in re.findall(r'\b[A-Z]\b',m[1])if x.lower() in keys)
    if not (fire or auto):return
    begin=re.search(r'\b(?:press\s+)?(Space(?:bar)?|Enter)\b[^.;]{0,34}\b(?:start|begin)\b',controls,re.I)
    start=begin[1].title().replace('bar','') if begin else ''
    if start not in keys:start=''
    focus=bool(re.search(r'\bclick\b.{0,26}\b(?:focus|anywhere to start)\b',controls,re.I))
    if re.search(r'\bclick\b',controls,re.I)and not focus:return
    reveal=None
    for key in ('Space','Enter'):
        if key in keys and re.search(r'\b'+key+r'(?:bar)?\s+(?:reverses?|changes?|swaps?|switches?)\b[^.;]{0,28}(?:colou?r|ground)',controls,re.I):
            if re.search(r'\b(?:reveal|invisible|hidden|invisib\w*)\b',theme,re.I):reveal=key
    story=bool(re.search(r'actions? (?:shown|displayed) on (?:the )?screen',controls,re.I))
    return dict(start=start,again=start if re.search('game over|again|restart',controls,re.I)else '',
        reveal=reveal,keys=sorted(keys),focus=focus,auto=auto,fire=fire,move=moves,
        vertical=bool(re.search(r'\b(?:vertical|up the screen|above)\b',theme,re.I)),tutorial=story)

def hinted(raw,book):
    q=raw.lower()
    if q in book['keys']:return q
    # Permit ambiguous glyphs only when exactly one named key fits.
    pairs=('s5','z2','o0','i1l','b8','g9')
    options=[k for k in book['keys'] if any(q in group and k in group for group in pairs)]
    if len(options)==1:return options[0]

def label(lines,book):
    t=' '.join(x['text'].strip()for x in lines if x['conf']>=.61)
    if re.search(r'\b(?:game\s*over|try again|restart|play again)\b',t,re.I):
        if book['again']:return 'retry',book['again']
        if book['focus'] and re.search(r'click (?:anywhere|to)',t,re.I):return 'focus',''
    if book['focus'] and re.search(r'click (?:anywhere |here )?to (?:start|play|begin)',t,re.I):return 'focus',''
    if book['start'] and re.search(r'\b(?:press|hit|tap)\s+'+book['start']+r'(?:bar)?\s+to\s+(?:start|play|begin)',t,re.I):return 'begin',book['start']
    if book['tutorial']:
        cmd=re.search(r'\b(?:[pf]ress|tap|hit|push)\s+([a-z0-9])\s+(?:multiple\s+times|repeatedly|several times|rapidly)\b',t,re.I)
        if cmd and hinted(cmd[1],book):return 'repeat',hinted(cmd[1],book)
        single=re.search(r'\b(?:[pf]ress|tap|push|hit)\s+(?:key\s+)?([a-z0-9])\s+to\s+(?:balance|control|boost|restore|refill|switch|charge|unleash|shield|fire|shoot|attack|defend|upgrade|accelerate|continue|move|jump|dodge|deploy)\b',t,re.I)
        if single and hinted(single[1],book):return 'single',hinted(single[1],book)
        cmd=re.search(r'\b(?:use|press|hit|tap)\s+(?:keyboard\s+)?(?:arrows?|arrow5|arrow\s+keys)\b',t,re.I)
        if cmd:return 'move',''
    return '',''

def reread(reader,image,book,lines,stalled=False):
    """Resolve a missed instruction. One malformed word must not keep an
    interactive tutorial waiting forever. Extra reads may only trigger a
    stated key, never reset the game or click a button."""
    if not book.get('tutorial'):return
    text=' '.join(q['text'] for q in lines if q['conf']>.46)
    if not stalled and not re.search(r'(?:ress|[Tt]ap|[Pp]ush|[Hh]it)\s+\S{1,3}\s+(?:to|multi|repea|rapid)',text):return
    # Require agreement under different resizings. A contradictory hint
    # is not actionable. The ordinary reader is reused without new weights.
    found=[]
    for width in (704,1280,1152):
        items=reader.scan(image,width,34)
        stage,key=label(items,book)
        if stage and stage not in ('repeat','single','move'):return
        if stage in ('repeat','single') and key and key in book['keys']:
            if found and (stage,key)!=found[0][:2]:return
            found.append((stage,key,items,width))
            if len(found)>=2:return stage,key,items,[x[-1] for x in found]

def pulse(keys,base,obs,meta):
    """Tap functional keys, keep directional keys down until the next decision."""
    n=obs.info['grid_frames']
    seq=[]
    left=n
    for k in keys:
        if not k or left<2:break
        use=base+[k] if len(base)<obs.info.get('max_keys',1) else [k]
        seq.append(dict(keys=use,buttons=[],duration_frames=1))
        seq.append(dict(keys=base,buttons=[],duration_frames=1))
        left-=2
    if left:seq.append(dict(keys=base,buttons=[],duration_frames=left))
    return Action('sequence',dict(steps=seq),meta=meta)
