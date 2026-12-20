"""A brief-specific action vocabulary for the generalist's direct actor.
The model still chooses the move, timing and combinations. Ambiguous
instructions and mixed controls keep the original interface.
"""
import re

POINTER=re.compile(r'\b(mouse(?:wheel|button)?|click\w*|[lr]mb|drag\w*|swipe\w*|touch\w*|cursor|pointer|trackpad|wheel|scroll\w*|pointing)\b|tap (?:on |anywhere|the screen|the button)',re.I)
KEYBOARD=re.compile(r'\b(?:arrow(?:s| ?keys?|right|left|up|down)?|key(?:s|board)?|space(?:bar)?|backspace|enter|wasd|escape|shift|ctrl|[wjz][, /]+[aik][, /]+[sk])\b',re.I)
DIRECTIONS=('Left','Right','Up','Down')
POINTER_ACTIONS='click clicks rclick drag move scroll mouse'.split()

def keyboard(info):
    controls=info.get('controls') or ''
    if not KEYBOARD.search(controls) or POINTER.search(controls):return
    if re.search(r'\b(?:input field|type your|text field|type the|enter your|type letters|chat|paste)\b',controls,re.I):return
    if re.search(r'\b(mouse|click\w*|cursor|pointer|[lr]mb|drag\w*|swipe\w*|touch\w*)\b',info.get('description') or '',re.I):return
    return controls

def vocabulary(controls):
    names=[]
    controls=re.sub(r'\b(?:the )?arrow keys (?:do nothing|are (?:unused|not used)|have no effect)\b','',controls,flags=re.I)
    if re.search(r'\barrow',controls,re.I):
        if re.search(r'\b(?:arrows|arrow keys?|four arrows)\b',controls,re.I)and not re.search(r'(?:left and right|right and left|up and down|down and up) arrow',controls,re.I):
            names.extend('Arrow'+d for d in DIRECTIONS)
        else:
            names.extend('Arrow'+d for d in DIRECTIONS if re.search(r'\b'+d+r'\b',controls,re.I))
    if re.search(r'\bwasd\b',controls,re.I):names+=list('wasd')
    for k in ('Space','Enter','Tab','Shift','Escape','Backspace'):
        word='space(?:bar)?'if k=='Space' else 'esc(?:ape)?'if k=='Escape' else k
        if re.search(r'\b'+word+r'\b',controls,re.I):names.append(k)
    for k in re.findall(r'(?<![\w])([A-Z])(?![\w])',controls):
        if k=='A' and not re.search(r'(?:(?:\bW[\s/,]+|\bpress |\bkey | or | and )A\b|\bA (?:and |or )?D\b|\bA[,/]\s*D\b)',controls,re.I):continue
        names.append(k.lower())
    extras=re.findall(r'\b([A-Z]|Escape|Space|Enter|Backspace|Esc)\s+(?:pauses|mutes|toggles (?:the )?(?:sound|music|pause)|resets|opens the menu)',controls)
    return [k for k in dict.fromkeys(names) if k.lower() not in {q.lower()for q in extras}]

FORMAT="""Choose your next keyboard move from the current screenshot and the controls.
Begin the line with tap for a key press and release, or hold for continuous movement. A tap is a single press with no number after the key. Only hold accepts a duration in milliseconds. For hold, join simultaneous keys with +. You can chain moves separated by semicolons. The game keeps moving while you think. For grid actions tap once for each step. Use wait 200 only to let a move finish. The grid overlay is only a visual aid."""
ACTOR="""You play this real-time game to maximize in-game progress. On a title or loss screen use the indicated start or restart key. During play identify the controlled object, choose a move towards the objective and avoid immediate danger. Respond with a single line of commands without explanation.
"""+FORMAT

def narrow(controls):
    keys=vocabulary(controls)
    if not keys:return ''
    tap=' | '.join('tap '+k for k in keys)
    motions=[k for k in keys if k.startswith('Arrow') or k in ('w','a','s','d')]
    if not motions or re.search(r'one (?:cell|tile|step)|per press|once per|press and release|hop one',controls,re.I):
        return 'Game commands: '+tap+'. '
    return 'Game commands: '+tap+'. For continuous motion: '+' | '.join('hold '+k+' 400' for k in motions)+'. '

def prepare(system,text):
    # Direct actions use the complete brief in every request. Scope changes
    # to that call only. Parallel background and specialist requests pass through.
    if 'Your commands:' not in text or 'How to play well:' not in system:return
    c=re.search(r'(?m)^Controls: (.*?)(?=\nGame time:)',text,re.S)
    if not c:return
    brief=text[:c.start()].split('Brief: ',1)[-1]
    controls=keyboard(dict(controls=c[1],description=brief))
    if not controls:return
    s=text.replace('Try something different (click a visible button, Enter, Space, other keys).','Try another valid key, duration or combination.')
    s=s.replace('The screenshot is NOW. Your commands:',narrow(controls)+'Use a valid command to make progress now. Your commands:')
    return ACTOR,s

def action_line(s,prompt):
    # Some instruct models output a single advertised key, e.g. "W".
    # Keep its meaning; do not infer that unlisted keys such as FIRE exist.
    if not isinstance(s,str):return s
    # The inherited grammar interprets a number after tap as a repeat
    # count (max 20). A time such as 200 cannot be a valid count.
    s=re.sub(r'(?i)(\b(?:tap|press)\s+[a-z0-9]+)\s+([0-9]+)(?:\s*ms)?(?=\s*(?:$|[;|]))',
             lambda m:m[1] if 20<int(m[2])<=3000 else m[0],s)
    if len(s.strip())>16:return s
    key=s.strip().lower()
    if 'Game commands: ' not in prompt:return s
    choices=re.findall(r'\btap ([A-Za-z0-9]+)\b',prompt.split('Game commands: ')[-1])
    names={k.lower():k for k in choices}
    if key not in names:return s
    return 'tap '+names[key]

def bind(e,base,coach=False):
    manager=e.MANAGER
    prior=manager.generate
    if not getattr(prior,'control_language',False):
        def generate(system,images,text,prefill,max_new,mode,*a,**kw):
            new=prepare(system,text)if mode=='line' else None
            if new:system,text=new
            result=prior(system,images,text,prefill,max_new,mode,*a,**kw)
            return action_line(result,text) if new else result
        generate.control_language=True
        manager.generate=generate
    if not coach:return base
    class WithBrief(base):
        def _plan_request(self,info,el,refused):
            reply=super()._plan_request(info,el,refused)
            c=keyboard(info)
            if not c:return reply
            s,imgs,text,*rest=reply
            guide=getattr(e,'COMMANDS',None)
            if guide and guide in s:s=s.replace(guide,FORMAT,1)
            text+='\n'+narrow(c)+'This game is controlled by keyboard. Choose commands and program outputs from tap, hold, wait. Use the indicated start key after a loss.'
            return (s,imgs,text,*rest)
    return WithBrief
