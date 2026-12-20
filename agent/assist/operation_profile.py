"""A brief may call for several operations. Keep physical permissions separate
from the continuous demand for a skill. Uncovered capabilities go to the retained
general agent. This file receives no title, genre, seed, file path or score."""
import numpy as np
import torch
from .play_meaning import MEANINGS
from .skill_reader import Reader
from .motion_alternatives import shared_motion
from .screen_bindings import supplement
from .effect_bank import chart
from .briefing import encode

def reader(path):
    return Reader(torch.load(path,map_location='cpu',weights_only=True),encode)

def interpret(info,readers):
    words=supplement(dict(description=info['description'],controls=info['controls']),[])
    try:book=shared_motion(words)
    except ValueError as exc:
        if 'too many function keys' not in str(exc):raise
        return None,np.zeros(len(MEANINGS),np.float32),None,dict(unsupported=0.)
    queries=[r.query(words,book,chart).demand.numpy() for r in readers]
    mix=np.mean(queries,0)
    q=dict(zip(MEANINGS,mix.tolist()))
    # Scores combine continuous needs. A missing capability cannot become a
    # keypress just because the language resembles another genre.
    horizontal=book.key_permission(1) and book.key_permission(7)
    vertical=book.key_permission(3) and book.key_permission(5)
    axes=int(horizontal)+int(vertical)
    extra=any(book.key_permission(i)for i in range(9,15))
    exclusive=max(q['camera'],q['choose_cell'],q['manage'],q['steer_or_turn'])
    safety=q['avoid']*(1.-exclusive)
    chance=dict(travel=0.,lateral=0.,point=0.,fighting=0.)
    if not book.pointer and not book.discrete and axes:
        independent=max(q['aim_with_pointer'],q['follow_pointer'],q['grid_step'])
        strength=safety*(1-independent)
        if not extra:
            if axes==1:chance['lateral']=strength
            else:chance['travel']=strength*(1.-q['jump'])
        elif axes==2:
            # An extra action is safe to leave untouched only when the
            # effects are automatic. More complex controls remain with Kite.
            chance['travel']=strength*q['auto_fire']*(1.-q['jump'])
    if book.pointer_permission(1) and not book.pointer_permission(2) and not book.held_buttons and not extra:
        score=q['aim_with_pointer']*q['attack']*(1.-max(exclusive,q['follow_pointer'],q['auto_fire']))
        if axes==0:chance['point']=score
        elif axes==2 and not book.discrete:chance['fighting']=score
    selected=max(chance,key=chance.get)
    return book,mix,selected if chance[selected]>=.57 else None,chance
