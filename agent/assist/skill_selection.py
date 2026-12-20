"""Match control needs to supported operations and preserve the general player.

An operation is offered only when the available inputs can express it. Every
game enters through the same description, controls and visible scene.
"""
import re
from .play_meaning import MEANINGS
from .bound_driver import Adjusted
from .field_policy import Move
from .timing_actions import Timed,timing_choice

# Variants allow one change at a time to be evaluated on the same start.
CHOICES={'reserve','guided','renew','together','rangehold','straight','risktap','icons'}

def configure(self,obs,demand):
    from .axis_v2 import AxisNavigator
    book=self.book
    if book is None:
        self.op=None
        return
    terms=dict(zip(MEANINGS,map(float,demand)))
    text=obs.info['description'].lower()+' '+obs.info['controls'].lower()
    # Reuse the higher-resolution timing controller only if the physical
    # action exists and the requested effect is compatible.
    if getattr(self,'arc',False):
        from .track_offer import offer
        self.danger=offer(obs.info,book)
        if self.danger is not None:
            self.op='angular'
            return
    t=timing_choice(obs.info)
    functions=[tuple(book.describe()['slots'][i])for i in range(9,15)if book.key_permission(i)]
    if t=='length' and not (book.pointer_permission(1)and 1 in book.held_buttons):t=None
    if t=='jump' and (('Space',)not in functions or terms['jump']<.48):t=None
    if t:
        self.clock=Timed(t)
        self.op='pace_'+t
        return
    if self.variant=='icons':
        from .role_offer import compatible,Briefing
        if compatible(book,terms,obs.info):
            self.op='objects'
            self.scene_roles=Briefing(self.manager,book,self.stats,kind=getattr(self,'icon_mode','compact'))
            return
    if self.variant in ('risktap','icons'):
        from .motion_signals import obstacle_role
        from .contact_window import Window
        binding=obstacle_role(obs.info)
        if binding and ((binding[0]=='left'and book.pointer_permission(1)and not book.held_buttons)
                        or (binding[0],)in functions):
            self.danger=Window(*binding,look=2.9)
            self.op='evade'
            return
    if self.op in ('point','fighting'):
        self.op=None
        return

    if self.op not in ('lateral','travel'):return
    options=book.active['direction']
    actor=Adjusted(obs.info,book,demand,'combine_retry',self.contact)
    def follow_axis(kind,pair):
        self.axis=AxisNavigator((kind,pair),obs.info)
        # The opener may already have spent several seconds on a title.
        # The observation timeout belongs to this controller, not the game.
        self.axis.last_valid=float(obs.elapsed_s)
    if self.op=='lateral':
        if actor.one==1:
            follow_axis('corridor',(options[3],options[2]))
            return
        if self.variant in ('reserve','straight'):
            follow_axis('objects',(options[0],options[1]))
            return
        if self.variant=='renew':
            actor=Move(obs.info,book,demand,'revisit',self.contact)
    else:
        # A direction key alone does not specify which way leads to progress.
        # Without a known travel objective, leave exploration and mixed goals
        # with the general agent unless avoiding contact is itself the objective.
        explicit=bool(re.search(r'\b(?:survive|survival|stay alive|as long as|last as long)\b',text))
        incompatible=max(terms['attack'],terms['manage'],terms['choose_cell'])
        # Where the two-axis demand already survived the language check,
        # reuse the score-trained movement model for open movement. Keep
        # commands requiring another input or an explicit objective separate.
        if getattr(self,'roam',False) and not actor.cross and not explicit and not functions and not book.pointer:
            self.drive=Move(obs.info,book,demand,'learn',self.contact)
            return
        if self.variant=='straight' or not actor.cross and (not explicit or incompatible>.4):
            self.op=None
            return
    self.drive=actor
