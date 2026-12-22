"""Retain controls by their effects and stage of play. No title or game id.
Block a reset or an irrelevant device only with direct evidence from the brief.
"""
from functools import lru_cache
from dataclasses import dataclass
import re
from .bindings import listed_keys,listed_name,valid_clauses
from gga.protocol import Action
BUTTON_RE=r'(?:[A-Z]|(?i:space(?:bar)?|esc(?:ape)?|enter|return|shift|backspace|tab|control|ctrl))'
PAST=re.compile(r'\b(?:after (?:a |the )?(?:game over|crash|death|loss|defeat|losing|dying)|when (?:you )?(?:lose|die)|to (?:retry|restart|play again)|try again|replay)\b',re.I)
START=re.compile(r'\b(?:to (?:start|begin|play|launch)|title(?: screen)?|start button|starts? the (?:game|round|run)|click (?:the )?(?:play|start)|start menu|press (?:any|a) key|click anywhere)\b',re.I)
POINT=re.compile(r'\b(?:mouse\w*|pointer|drag\w*|click\w*|tap(?:ping)?|trackpad|cursor|lmb|rmb|swipe\w*|hover\w*|touch\w*)\b',re.I)
OPEN=re.compile(r'\b(?:on[- ]screen|on (?:the )?screen|shown|listed|instructions|any key|text|typing|type|some keys|other keys|other actions|more controls|select a mode|different controls)\b',re.I)
GAME=re.compile(r'\b(?:move\w*|climb\w*|strike\w*|fire\w*|shoot\w*|interact\w*|duck\w*|speed\w*|attack\w*|jump\w*|build\w*|launch\w*|cut\w*|reverse\w*|turn\w*|fly|steer\w*|dash\w*|dive\w*|paddle\w*|accelerate\w*|throw\w*|collect\w*|rotate\w*|slide\w*|match\w*|pick\w*|shield\w*|push\w*|during play|in play)\b',re.I)
ADMIN=re.compile(r'\b('+BUTTON_RE+r')\s+(?i:(?:key\s+)?(?:to\s+)?(?:reset(?:s)?(?=\s*(?:(?:the |your )?(?:board|puzzle|game|run|level))?\s*(?:[,.!;)]|$))|(?:toggle\w*\s+)?(?:the )?(?:pauses?|mutes?|help|music|sound|settings|instructions)\b))')

def named(keys):
    return ' '.join(sorted(keys))

@dataclass(frozen=True)
class Scope:
    controls:str
    allowed:frozenset
    blocked:frozenset
    admin:frozenset
    keys_only:bool
    mouse_only:bool
    closed:bool
    interactive:bool
    initial:frozenset
    reusable:frozenset
    def denies(self,key):
        name=listed_name(key)
        if name in self.blocked or name in self.admin:return True
        if not self.closed:return False
        return bool(self.mouse_only or (self.allowed and name not in self.allowed))
    def hint(self):
        parts=[]
        if self.keys_only:parts.append('Use only keyboard input. No pointer actions.')
        if self.mouse_only:parts.append('Use only the pointer.')
        if self.closed and self.allowed:parts.append('Available keys: '+named(self.allowed)+'.')
        if self.admin:parts.append('Do not use '+named(self.admin)+' for gameplay.')
        if self.blocked:parts.append('Disabled keys: '+named(self.blocked)+'.')
        if self.initial:parts.append('Use for starting or retrying when prompted: '+named(self.initial)+'.')
        if self.reusable:parts.append('These keys also act during play: '+named(self.reusable)+'.')
        return ' '.join(parts)
    def limit(self,act):
        if not act:return act,()
        tool=act.tool
        p=act.params or {}
        if tool in ('skip','wait'):return act,()
        removed=set()
        if self.keys_only and tool in ('click','drag','scroll','move','double_click','mouse_down','mouse_up','mouse_move'):
            removed.add('pointer')
        if tool=='press_key' and p.get('key') and self.denies(p['key']):
            removed.add(p['key'])
        if tool=='sequence':
            steps=[]
            for step in p.get('steps',[]):
                q=dict(step)
                strip={k for k in q.get('keys',[])if self.denies(k)}
                if strip:
                    removed.update(strip)
                    q['keys']=[k for k in q['keys'] if k not in strip]
                if self.keys_only and q.get('buttons'):
                    removed.add('pointer')
                    q['buttons']=[]
                steps.append(q)
            if removed and any(q.get('keys')or q.get('buttons')or
                (q.get('x')is not None and not self.keys_only)for q in steps):
                return Action(tool,dict(p,steps=steps),meta=act.meta),tuple(sorted(removed))
        if not removed:return act,()
        return Action('skip',{},meta=act.meta),tuple(sorted(removed))

@lru_cache(maxsize=48)
def interpret(controls,description='',infer_device=True):
    clear,disabled=valid_clauses(controls)
    allowed=set(listed_keys(clear))-disabled
    fixed=bool(clear.strip())and not OPEN.search(clear)
    only_mouse=bool(re.search(r'\b(?:mouse[- ]only|no keyboard|keyboard (?:is )?(?:not used|disabled))\b',clear,re.I))
    no_pointer=bool(re.search(r'\b(?:no mouse|keyboard[- ]only|mouse (?:is )?(?:not used|disabled))\b',clear,re.I))
    # An "any key" introduction can leave the key list open without
    # implying a mouse interface. Do not close other unlisted controls.
    any_start=re.search(r'\b(?:press|hit|use) (?:any|a) key to (?:start|begin|play)\b',clear,re.I)
    more_keys=infer_device and any_start and not re.search(r'\b(?:other actions|additional controls|type|input field|instructions|different controls)\b',clear,re.I)
    keyboard=bool(allowed)and(no_pointer or ((fixed or more_keys)and not POINT.search(clear+' '+description)))and not only_mouse
    admin=set()
    intro=set()
    play=set()
    chunks=re.split(r'[;.!\n]|,\s+(?=(?:[A-Z]\b|Space\b|Enter\b|Esc(?:ape)?\b|Backspace\b))',clear)
    for line in chunks:
        if not line.strip():continue
        keys=set(listed_keys(line))&allowed
        if START.search(line.split('(')[0]) or START.search(line) and not PAST.search(line):intro.update(keys)
        if GAME.search(line):play.update(keys)
    for m in ADMIN.finditer(clear):
        name=listed_name(m[1])
        if name in allowed and name not in play and name not in intro:admin.add(name)
    for pair in re.finditer(r'\b('+BUTTON_RE+r') (?:or|/) ('+BUTTON_RE+r') (?:pauses?|mutes?)\b',clear):
        names=set(listed_name(q)for q in pair.groups())
        admin.update((names&allowed)-play-intro)
    if re.search(r'\b(?:reset|rewind|restart)\b',description,re.I):admin.clear()
    active=bool(re.search(r'\b(?:slide|move|choose|select|build|swap|drag|place|match|remove|flip)\w*\b',clear,re.I))
    # A puzzle that opens directly has no start menu. A restart key alone
    # never makes this a start screen.
    board=bool(active and re.search(r'\b(?:grid|tiles?|squares?|board|puzzle|cells?)\b',clear,re.I)
               and not re.search(r'\b(?:start(?! over)|begin|title|play now|click play|to play)\b',clear,re.I)and not OPEN.search(clear))
    return Scope(controls,frozenset(allowed-admin),frozenset(disabled),frozenset(admin),
            bool(keyboard),only_mouse,fixed,board,frozenset(intro-play-admin),frozenset(intro&play))
def read(info,infer_device=True):
    return interpret(info.get('controls','')or'',info.get('description','')or'',infer_device)

def install(e,player,infer_device=False):
    # Also guide the fallback generator. Its original brief and all original
    # screenshots remain available; guidance need not describe every action.
    class BriefPlayer(player):
        def _scoped_hint(self,info):
            memo=getattr(self,'_scope_note','')
            hint=read(info,infer_device).hint()
            return (hint+' '+memo).strip()
        def _act_prompt(self,info,el,refused,skey):
            msg=super()._act_prompt(info,el,refused,skey)
            hint=self._scoped_hint(info)
            if not hint:return msg
            msg=msg.replace('Try something different (click a visible button, Enter, Space, other keys).','Try another documented action or timing.')
            tail='The screenshot is NOW. Your commands:'
            return msg.replace(tail,hint+'\n'+tail)
        def _plan_request(self,info,el,refused):
            result=super()._plan_request(info,el,refused)
            hint=self._scoped_hint(info)
            if not hint:return result
            system,images,prompt,*rest=result
            return (system,images,prompt+'\n'+hint,*rest)
        def reset_game(self):
            self._scope_note=''
            return super().reset_game()
    name=getattr(e,'play_start_name',None) or ('StartStepAgent' if hasattr(e,'StartStepAgent')else'Agent')
    host=getattr(e,name)
    class Scoped(host):
        def _new_game(self,info):
            self._rejected=0
            return super()._new_game(info)
        def _menu_state(self,obs,scene):
            res=super()._menu_state(obs,scene)
            if self.on_menu and self.menu_now is self.opening and obs.elapsed_s<=e.PROBE_OPEN_S:
                if read(obs.info,infer_device).interactive:self.on_menu=False
            return res
        def step(self,obs,tools):
            out=super().step(obs,tools)
            try:
                scope=read(obs.info,infer_device)
                cmd,removed=scope.limit(out)
                support=getattr(self.gemma,'reaction',None)
                if not removed:
                    if out and out.tool not in ('skip','wait'):self._rejected=0
                    return out
                why='Use controls from the brief. Blocked '+named(removed)+'.'
                self.gemma._scope_note=why
                if support is not None:
                    stats=support.stats
                    stats['filtered']=stats.get('filtered',0)+1
                    stats['last_filtered']=list(removed)
                if cmd.tool=='skip':
                    self._rejected=getattr(self,'_rejected',0)+1
                    if self._rejected>=2 and getattr(getattr(self.gemma,'ctl',None),'on',False):
                        self.gemma._ctl_stop(why,obs.elapsed_s,drop=True)
                        self._rejected=0
                return cmd
            except (ValueError,TypeError,AttributeError,KeyError) as exc:
                support=getattr(self.gemma,'reaction',None)
                if support is not None:support.stats['contract_error']=type(exc).__name__
                return out
    setattr(e,name,Scoped)
    e.play_start_name=name
    return BriefPlayer
