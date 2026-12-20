"""Offer one movement mechanism if the document presents two ways to steer.
Leave independent targeting and camera controls untouched.
"""
from .contract import has,clauses
from .bindings import evidence
from dataclasses import replace

def alternatives(text):
    combined=False
    for section in clauses(text):
        if not has(r'\b(?:mouse|drag|pointer|joystick|cursor)\b',section):continue
        if (has(r'\b(?:fire|shoot|aim|attack|hit|throw|camera|look|view|place|select)\w*\b',section)
            or not has(r'\b(?:or|alternatively|instead)\b',section)
            or not has(r'\b(?:arrows?|wasd|keys)\b',section)
            or not has(r'\b(?:move|steer|drive|fly|walk|control|joystick)\w*\b',section)):
            return False
        combined=True
    return combined

def shared_motion(info):
    book=evidence(info)
    if book.discrete or not book.pointer or not alternatives(info['controls']):return book
    if not all(book.key_permission(i)for i in (1,3,5,7)):return book
    active=dict(book.active,mouse=[1,0,0])
    return replace(book,active=active,pointer=False,held_buttons=())
