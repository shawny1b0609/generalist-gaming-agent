"""A scene description can refer to several roles at once.
Score all plausible assignments and avoid contradictory control/goal choices.
Color names belong only to matching the wording of this specific briefing.
"""
import numpy as np,re,itertools
from .piece_language import term
from .piece_groups import assign

def cues(info):
    description=info['description'].lower()
    palette=r'(blue|cyan|red|green|yellow|orange|purple|pink|black|white|gray|grey)\b'
    verbs=dict(self=r'are|use|fly|pilot|control|guide|move|drive|steer|play(?: as)?|help|operate',
               collect=r'get|eat|collect|pick up|gather|find|catch|reach|take|grab',
               avoid=r'avoid|dodg(?:e|ing)|hide from|escape|evade|run from',
               attack=r'shoot(?: at)?|destroy|hit|kill|fight|attack|eliminate',
               drop=r'deliver to|back to|carry to|head for|reach the exit at')
    colors={}
    for key,verb in verbs.items():
        match=re.search(r'\b(?:'+verb+r')\s+(?:(?:a|an|the|your|all|any|glowing|small|big|little|large|moving)\s+){0,3}'+palette,description)
        if match:colors[key]=match[1].replace('grey','gray')
    needs={
        'self':True,
        'drop': bool(re.search(r'\b(deliver\w*|bring\w*|return\w*|carr(?:y|ying)|deposit\w*|exit)\b',description)),
        'collect':bool(re.search(r'\b(pick.?up|collect\w*|gather\w*|eat\w*|grab\w*|loot|picks up|catch\w*)\b',description)),
        'avoid':bool(re.search(r'\b(avoid\w*|dodg\w*|surviv\w*|evad\w*|escape|without being hit|hazard\w*|hide from)\b',description)),
        'attack':bool(re.search(r'\b(shoot\w*|aim\w*|fire|firing|attack\w*|fight\w*|hit|destroy\w*)\b',description+' '+info['controls'].lower())),
    }
    return colors,needs

def solve(info,items,labels):
    if not items or not isinstance(labels,dict):return {}
    color,needs=cues(info)
    rough=assign(labels,items)
    n=len(items)
    prototypes=[q['raw'][0]for q in items]
    sizes=np.sqrt([x[7] for x in prototypes])
    shades=[term(x)for x in prototypes]
    groups=np.array([q['examples']for q in items])
    salience=np.clip(np.log(sizes/sizes.max()),-3,0)
    # One score per visible candidate plus the option of not seeing it.
    cost={}
    for k,use in needs.items():
        if not use:continue
        value=.58*salience
        if k in ('self','drop'):value-=np.minimum(3,groups-1)*1.23
        if k=='avoid':value+=np.minimum(3,groups-1)*.75
        if k=='collect':value-=np.maximum(0,-salience-1.35)
        # A field of tiny repetitive particles is weak evidence of danger.
        if k in ('avoid','attack','self'):
            value-=np.maximum(0,-salience-1.06)*4.7
        if k in rough:value[rough[k]['id']-1]+=2.32
        if k in color:
            word=color[k]
            match=np.array([word in t.split()or word=='black'and 'dark' in t for t in shades])
            if match.any():
                value+=np.where(match,4.9,-1.95)
        bias={'self':.15,'avoid':.62,'collect':.3,'drop':.26,'attack':0.}[k]
        if k in color:bias=0.
        cost[k]=np.r_[-bias,value]
    allowed=[k for k in ('self','collect','drop','avoid')if k in cost]
    scores=np.zeros((n+1,)*len(allowed))
    for j,key in enumerate(allowed):
        pick=[1]*len(allowed);pick[j]=n+1
        scores+=cost[key].reshape(pick)
    ii=np.ogrid[tuple(slice(n+1) for k in allowed)]
    for a,b in itertools.combinations(range(len(allowed)),2):
        scores-=((ii[a]==ii[b])&(ii[a]!=0))*50.
    values=np.unravel_index(scores.argmax(),scores.shape)
    bindings={k:int(x)for k,x in zip(allowed,values)if x}
    if 'attack'in cost:
        values=cost['attack'].copy()
        for key in ('self','collect','drop'):
            if key in bindings:values[bindings[key]]=-100
        target=int(values.argmax())
        if target:bindings['attack']=target
    return assign(bindings,items)
