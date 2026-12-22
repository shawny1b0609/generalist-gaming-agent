"""A CPU operation proposed by language and checked against the current controls.
The menu, scripted sample handlers, and other skills of the released agent run
unchanged. No inference from the game name.
"""
import numpy as np
from pathlib import Path
from gga.protocol import Action

class Response:
    def __init__(self,path,variant='learn'):
        import cv2,torch
        from .operation_profile import reader
        from .contact_model import load
        from .briefing import encode
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.variant=variant
        self.path=Path(path)
        self.reader=[reader(self.path/k)for k in ('broad.pt','words.pt')]
        self.contact=load(self.path/'safety.pt')
        encode([dict(description='',controls='')])
        self.reset()
    def reset(self):
        if getattr(self,'review',None) is not None:self.review.close()
        self.review=None
        if getattr(self,'op',None)=='choose' and self.scene_roles is not None:self.scene_roles.close()
        if hasattr(getattr(self,'scene_roles',None),'retire'):self.scene_roles.retire()
        self.signature=None
        self.op=None
        self.axis=None
        self.drive=None
        self.previous=-1
        self.pointer=None
        self.clock=None
        self.danger=None
        self.scene_roles=None
        self.cue=None
        self.refusals=0
        self.stats=dict(offers=0,refused=0,passes=0,play_errors=0)
    def open(self,obs):
        from .operation_profile import interpret
        from .field_policy import Move
        if getattr(self,'direct_start',False):
            from single_entry import begin
            if begin(self,obs):return
        self.book,demand,self.op,self.chance=interpret(obs.info,self.reader)
        if getattr(self,'approach',False):
            from .close_action import offered as in_reach,Approach
            attack=in_reach(self.book,obs.info)
            if attack:
                self.op='approach'
                self.scene_roles=Approach(self.book.active,attack,self.stats,'lead' if getattr(self,'intercept_course',False) else 'firm')
                self.stats['request']=self.op
                return
        if getattr(self,'cross',False):
            from .go_through import offered as crossing,Across
            if crossing(self.book,obs.info):
                self.op='across'
                recognition='verify' if getattr(self,'relearn',False) else 'refresh'
                if getattr(self,'relearn_in_place',False):recognition='repaint'
                if getattr(self,'size_evidence',False):recognition='measure'
                if getattr(self,'reaction_margin',False):recognition='buffer'
                if getattr(self,'overlapping_flow',False):recognition='convoy'
                self.scene_roles=Across(self.book.active,self.stats,recognition)
                self.stats['request']=self.op
                return
        if getattr(self,'check_lane',False):
            from .lane_offer import available,Avoid
            layout=available(self.book,obs.info)
            if layout:
                self.op='lane'
                self.scene_roles=Avoid(layout,self.stats)
                self.stats['request']=self.op
                return
        if getattr(self,'can_drive',False):
            from road_reader import Drive
            handler=Drive(obs.info,'rally',self.stats)
            if handler.keys:
                self.op='drive'
                self.scene_roles=handler
                self.stats['request']=self.op
                return
        if getattr(self,'attempt',False)or getattr(self,'try_route',False):
            from motion_offer import proposal,TryMotion
            trial=proposal(self.book,obs.info)
            if trial and (getattr(self,'attempt',False)or trial[0] in ('pace','leap')):
                self.scene_roles=TryMotion(trial,obs.info,self.stats)
                self.op='practice'
                self.stats['request']=self.op
                return
            if self.trial_only:
                self.op=None
                return
        if getattr(self,'intercept',False):
            from incoming_targets import task as targeting,Seek
            method=targeting(obs.info)
            if method and self.book is not None and self.book.pointer:
                prediction='lead' if method=='hold' else 'point'
                self.op='intercept'
                self.stats.update(request=self.op,style=method,prediction=prediction)
                self.scene_roles=Seek(method,prediction,self.stats)
                return
        if getattr(self,'choose_board',False):
            from choice_board import suitable,Board
            if suitable(obs.info,self.book):
                if self.linked:
                    from linked_choices import Choices as Board
                self.scene_roles=Board(self.manager,obs.info,self.stats)
                if self.linked:self.scene_roles.literal=self.literal
                self.op='choose'
                self.stats['request']=self.op
                return
            if self.board_only:
                self.op=None
                return
        if getattr(self,'arrangement',False):
            from .layout_actions import task,Align,Arrange
            role=task(obs.info,self.book)
            if role:
                self.op=role
                self.stats['request']=role
                self.scene_roles=Align(self.stats) if role=='align' else Arrange(self.manager,self.stats,getattr(self,'continuity',False))
                return
        if getattr(self,'recognized_flight',False):
            from .flight_offer import ability,Shelter
            key=ability(obs.info,self.book)
            if key is not None:
                self.scene_roles=Shelter(self.book,key,obs.info,self.stats)
                self.op='shelter'
                self.stats['request']=self.op
                return
        if getattr(self,'area',False):
            from .impact_offer import area_needed,Burst
            action=area_needed(self.book,obs.info)
            if action:
                self.scene_roles=Burst(self.book,action,self.stats)
                self.op='burst'
                self.stats['request']=self.op
                return
        if getattr(self,'recognize_ui',False):
            from .ui_offer import Interface,family
            need=family(self.book,obs.info)
            if need:
                self.scene_roles=Interface(self.manager,need,self.stats,self.ranked,getattr(self,'enabled_first',False))
                self.scene_roles.coverage=getattr(self,'construction',False)
                self.op='action_items'
                self.stats.update(request=self.op,need=need)
                return
        if getattr(self,'recognize_cue',False):
            from .cue_match import press_shape,PiecePlayer
            demand_cue=press_shape(obs.info)
            if demand_cue:
                self.op='match'
                self.cue=PiecePlayer(demand_cue)
                self.stats['request']=self.op
                return
        if self.variant not in ('learn','analytic','fixed'):
            from .skill_selection import CHOICES,configure
            assert self.variant in CHOICES
            configure(self,obs,demand)
            if self.op=='objects' and getattr(self,'adjust_motion',False):
                self.scene_roles.adjust_motion=True
                self.scene_roles.object_capacity=getattr(self,'object_capacity',False)
                if getattr(self,'learn_direction',False):self.scene_roles.direction_path=self.path/'route.pt'
            self.stats['request']=self.op or 'general'
            self.stats['support']=self.variant
            return
        self.stats['request']=self.op or 'general'
        self.stats['strength']=round(max(self.chance.values()),4)
        if self.op in ('point','fighting'):
            self.op=None

        elif self.op in ('lateral','travel'):
            self.drive=Move(obs.info,self.book,demand,self.variant,self.contact)
            if self.op=='lateral':
                from .axis_v2 import AxisNavigator
                d=self.book.active['direction']
                if self.drive.one==1:
                    self.axis=AxisNavigator(('corridor',(d[3],d[2])),obs.info)
                elif self.variant=='analytic':
                    self.axis=AxisNavigator(('objects',(d[0],d[1])),obs.info)
    def step(self,obs):
        signature=(obs.info['controls'],obs.info['description'])
        if obs.frame<=self.previous or signature!=self.signature:
            self.reset()
            self.previous=obs.frame
            self.signature=signature
            self.open(obs)
        self.previous=obs.frame
        if self.op is None:return None
        if (obs.last_action or {}).get('dropped'):
            self.refusals+=1
            self.stats['refused']=self.refusals
            if self.refusals>=2:
                self.op=None
                return None
        if self.cue is not None:
            action=self.cue.step(obs)
            if action and action.tool=='click':self.stats['hits']=1+self.stats.get('hits',0)
            return action
        if self.scene_roles is not None:
            reply=self.scene_roles.step(obs)
            if reply is None:
                self.op=None
                self.stats['handoff']=obs.frame
            return reply
        if self.clock is not None or self.danger is not None:
            cmd=self.clock.step(obs,None) if self.clock is not None else self.danger.step(obs)
            if cmd is None:
                self.op=None
                self.stats['handoff']=obs.frame
            return cmd
        if self.axis is not None:
            act=self.axis.step(obs)
            if act is not None:return act
            if self.axis.handed:
                self.axis=None
                self.op=None
                self.stats['handoff']=obs.frame
            return None
        if self.pointer is not None:return self.pointer.step(obs,[])
        from .student import sequence
        found=self.drive.choose(obs)
        if found is None:return None
        keys,meta=found
        if not all(self.book.key_permission(int(v))for v in keys):return None
        if 'alternatives' in meta:
            self.stats.update(changes=int(meta['alternatives']),signatures=int(meta['distinct']))
        program=sequence(self.book.active,keys,[0]*len(keys),None,obs.info)
        return Action('sequence',program,meta=dict(skill='contact',**meta))

def install(e,path,variant='learn'):
    from .response_sets import components
    features=components(variant)
    if 'visible_queries'in features:
        from query_palette import install as visible_queries
        visible_queries(e)
    if 'entry_gate' in features:
        # The local engine has defined the dispatcher already. The competition
        # notebook defines it later, and calls this factory in a separate cell.
        from .entry_control import bind as entry
        mode='lead' if 'forecast_target'in features else 'still' if 'track_target'in features else None
        def add_entry_control(base):
            if 'mapaim'in features:
                from .map_pointer import guided
                pursuit='space' if 'keep_range'in features else 'threat' if 'see_target'in features else None
                if 'watch_contact' in features:pursuit='bypass'
                guided('camera'in features,pursuit,e.MANAGER if 'ask_aim'in features else None)
            wrapped=entry(base,path,mode,'later_click'in features)
            if 'identify_inputs'in features:
                from .use_discoveries import attach as explore
                wrapped=explore(wrapped)
            if 'steer_road'in features:
                from .road_guide import attach as steer
                wrapped=steer(wrapped)
            if 'observed_passage'in features:
                from .coupled_controls import attach as follow_course
                wrapped=follow_course(wrapped)
            if 'line_of_fire'in features:
                from .ranged_offer import attach as combat
                wrapped=combat(wrapped)
            if 'calibrate_row'in features:
                from .ordered_option import attach as position_action
                wrapped=position_action(wrapped)
            if 'resume'in features:
                if 'two_labels'in features:
                    from .read_ending import attach as restart
                    wrapped=restart(wrapped,'pair_read'in features)
                else:
                    from .resume_play import attach as restart
                    wrapped=restart(wrapped,'explicit_replay'not in features)
                if 'entry_memory'in features:
                    from .return_path import attach as return_after_end
                    wrapped=return_after_end(wrapped)
            if 'construction'in features:
                from .placement_use import attach as site_start
                wrapped=site_start(wrapped,'income' if 'advance_budget' in features else 'efficient')
            meaning='key_meaning'in features
            if meaning:from .control_effects import climb,shoot,walk
            if 'cell_moves'in features:
                from .step_board import attach as cell_control
                wrapped=cell_control(wrapped,walk) if meaning else cell_control(wrapped)
            if 'keyboard_ship' in features:
                from .flight_screen import attach as flight_control
                flight='visualtest' if 'screen_effects'in features else 'visual'
                if 'recheck_keys'in features:flight+='read'
                wrapped=flight_control(wrapped,flight,'predict_threat' in features,shoot if meaning else None)
            if 'runway'in features:
                from .runway_offer import attach as jump_control
                mode_jump='runupbreakadapt' if 'recover_motion'in features else 'runup'
                wrapped=jump_control(wrapped,mode_jump,climb) if meaning else jump_control(wrapped,mode_jump)
            if 'keep_active'in features:
                from .live_click import attach as check_control
                wrapped=check_control(wrapped)
            if 'visible_traits' in features:
                from .trait_player import attach as read_choices
                wrapped=read_choices(wrapped)
            if 'opening_hints' in features:
                from .opening_lesson import capture
                wrapped=capture(wrapped,path)
            if 'on_off' in features:
                from .switch_move import attach as activate
                wrapped=activate(wrapped)
            if 'free_steering'in features:
                from .area_steering import attach as use_motion
                setting='patchoutcomeoncelaststream' if 'learn_contact'in features else 'patch'
                if 'aligned_flow'in features:setting+='smooth'
                wrapped=use_motion(wrapped,setting,'calibrate_step'in features)
            if 'read_families'in features:
                from .collect_scene import attach as load_inventory
                test='witness' if 'ground_player'in features else ''
                if 'bigger_impulse'in features:test+='wide'
                if 'late_verification'in features:test+='ondoubt'
                if 'region_return'in features:test+='region'
                if 'market'in features:test+='price'
                if 'measured_return'in features:test+='neutralbordersafe'
                if 'keep_actor'in features:test+='keepbody'
                if 'seek_new'in features:test+='newlook'
                if 'cause_meter'in features:test+='effect'
                if 'resource_level'in features:test+='supply'
                if 'shared_pickups'in features:test+='shareditems'
                if 'side_trip'in features:test+='budget'
                if 'seek_often'in features:test+='earlylook'
                wrapped=load_inventory(wrapped,e.MANAGER,'batch' if 'one_question'in features else 'pieces',
                                       'return_only'in features,'check_transport'in features,test)
            if 'vertical_button'in features:
                from .vertical_offer import attach as vertical_button
                wrapped=vertical_button(wrapped,path,'fixed_impulse'not in features,'inset' in features,existing='keep_timing'in features)
            if 'late_return' in features:
                from .visible_return import attach as when_stuck
                wrapped=when_stuck(wrapped,path)
            if 'clock' in features:
                from .rendezvous import attach as timed
                wrapped=timed(wrapped,path)
            if 'angle' in features:
                from .sight_drag import attach as aim_before_release
                wrapped=aim_before_release(wrapped,path)
            if 'route_click' in features:
                from .click_route import attach as choose_routes
                wrapped=choose_routes(wrapped,path,'timed_route' in features)
            if 'hit_field' in features:
                from .hit_field import attach as hit_moving
                wrapped=hit_moving(wrapped,path,'click_effect'in features,'hover_reveal'in features,'longer_light'in features)
            if 'see_target'in features:
                from .free_aim import attach as launch_aim
                wrapped=launch_aim(wrapped,path)
            if 'directional'in features:
                from .directional_aim import attach as place_to_aim
                wrapped=place_to_aim(wrapped,path)
            if 'rolling_faces'in features:
                from .pivot_field import attach as turn_surface
                wrapped=turn_surface(wrapped,path,'two_arrivals'in features,'only_connected'in features)
            if 'fresh_round'in features:
                from .round_inputs import attach as confirm_round
                wrapped=confirm_round(wrapped)
            if 'show_when'in features:
                from .cue_use import attach as react_to_signals
                wrapped=react_to_signals(wrapped,path)
            if 'cells'in features:
                from .board_spacing import attach as dimension
                from .play_cells import attach as playable
                wrapped=playable(dimension(wrapped),path)
            if 'visible_contact'in features:
                from visible_contact import attach as defend
                wrapped=defend(wrapped)
            return wrapped
        e.add_entry_control=add_entry_control
        if hasattr(e,'Repeated'):e.Repeated=e.add_entry_control(e.Repeated)
    signal='cue' in features
    separate='split' in features
    arc='arc' in features
    board_only=variant in ('board','linked','literal')
    trial_only=variant in ('motion','enter')
    guard='attempt' in features or 'board' in features or signal or separate or arc or variant in ('interlock','screenroles')
    if 'icons' in features:variant='icons'
    elif guard:variant='risktap'
    basis=e.MODEL_AGENT
    class Supported(basis):
        def __init__(self):
            super().__init__()
            self._prior_hold=None
            self.reaction=Response(path,variant)
            self.reaction.approach='approach' in features
            self.reaction.intercept_course='intercept_course'in features
            self.reaction.cross='across' in features
            self.reaction.relearn='relearn_speed'in features
            self.reaction.relearn_in_place='relearn_in_place'in features
            self.reaction.size_evidence='size_evidence'in features
            self.reaction.reaction_margin='reaction_margin'in features
            self.reaction.overlapping_flow='overlapping_flow'in features
            self.reaction.check_lane='lane' in features
            self.reaction.adjust_motion='approach_law' in features
            self.reaction.learn_direction='ranker'in features
            self.reaction.construction='construction'in features
            self.reaction.object_capacity='object_capacity'in features
            self.reaction.attempt='attempt' in features
            self.reaction.try_route='travel' in features
            self.reaction.can_drive='drive' in features
            self.reaction.trial_only=trial_only
            self.reaction.direct_start='one_entry' in features
            self.reaction.steps_only='step_open' in features
            self.reaction.choose_board='board' in features
            self.reaction.board_only=board_only
            self.reaction.linked='linked' in features
            self.reaction.literal='literal' in features
            self.reaction.intercept='incoming' in features
            if self.reaction.choose_board:self.reaction.manager=e.MANAGER
            self.reaction.roam='roam' in features
            self.reaction.ranked='priority' in features
            self.reaction.enabled_first='available' in features
            self.reaction.area='burst' in features
            self.reaction.recognized_flight='flight' in features
            self.reaction.arrangement='arrangement' in features
            self.reaction.continuity='continuity' in features
            self.reaction.recognize_ui='interface' in features
            self.reaction.recognize_cue=signal
            self.reaction.arc=arc
            if variant=='icons':
                self.reaction.manager=e.MANAGER
                self.reaction.icon_mode='identity' if 'identity' in features else 'split' if separate else 'compact'
        def _new_game(self):
            self.prevented=None
            super()._new_game()
            if 'evidence' in features:
                from interaction_memory import Evidence,instrument
                self.effects=Evidence()
                self.ctl_track=instrument(e,e.CtlTracker,self)
        def _step(self,obs,tools):
            if 'evidence' not in features:return super()._step(obs,tools)
            self.grid_input=obs
            try:return super()._step(obs,tools)
            finally:self.grid_input=None
        def _log_text(self,n):
            if 'evidence' in features and self.effects.recent:
                return self.effects.history(n)
            return super()._log_text(n)
        def _ctl_brief(self,el):
            text=super()._ctl_brief(el)
            if 'evidence' in features:
                info=self.effects.summary(el)
                if info:
                    st=self.reaction.stats
                    st['informed']=st.get('informed',0)+1
                    text+='\n'+info
            return text
        def _warnings(self,refused,skey):
            warning=super()._warnings(refused,skey)
            if 'evidence' in features and warning:
                warning=warning.replace('Try something different (click a visible button, Enter, Space, other keys).',
                          'Check the listed controls and the screen. Try a different listed action or timing.')
            if 'keep_active'in features and getattr(self,'prevented',None):
                x,y,meaning,t=self.prevented
                if 0<=self.last_elapsed-t<14.:
                    warning+='\nYour last request at pixel (%d, %d) was skipped. It would select %s during active play. Continue the run.'%(x,y,meaning)
            return warning
        def _ctl_step(self,frame,el,delta,refused,W,H,skey):
            current=self.ctl
            previous_n=getattr(current,'n',0)
            result=super()._ctl_step(frame,el,delta,refused,W,H,skey)
            if 'feedback' in features:
                try:
                    from match_feedback import remember
                    self._detected=remember(self,current,previous_n,el)
                except Exception as exc:
                    self._detected=None
                    self.reaction.stats['capture_error']=type(exc).__name__
            return result
        def _plan_request(self,info,el,refused):
            base=super()._plan_request(info,el,refused)
            if 'feedback' in features:
                self._preview=None
                try:
                    from match_feedback import attach
                    return attach(e,self,base,el,self.reaction.stats)
                except Exception as exc:
                    self.reaction.stats['feedback_error']=type(exc).__name__
                    return base
            if 'glossary' not in features:return base
            try:
                from object_menu import prepare
                return prepare(e,self,base,self.reaction.stats)
            except Exception as exc:
                self._sample_macros={}
                self.reaction.stats['glossary_error']=type(exc).__name__
                return base
        def _ctl_advice(self,out):
            if 'feedback' in features and getattr(self,'_preview',None) is not None:
                previous=self._preview
                self._preview=None
                result=super()._ctl_advice(out)
                changed=self.ctl is not previous
                key='removed' if self.ctl is None else ('changed' if changed else 'kept')
                stats=self.reaction.stats
                stats[key]=stats.get(key,0)+1
                return result
            if 'glossary' in features:
                from object_menu import bind
                out=bind(out,getattr(self,'_sample_macros',{}),self.reaction.stats)
            if 'format' in features:
                from coach_format import normalize
                prepared=normalize(out)
                if prepared!=out:
                    stats=self.reaction.stats
                    stats['untagged']=stats.get('untagged',0)+1
                    prev=self.ctl
                    result=super()._ctl_advice(prepared)
                    if self.ctl is not prev and self.ctl is not None and self.ctl.on:
                        stats['restored']=stats.get('restored',0)+1
                    return result
            return super()._ctl_advice(out)
        def reset_game(self):
            self._prior_hold=None
            self._detected=self._preview=None
            self._no_effect=None
            self._sample_macros={}
            if hasattr(self,'reaction'):self.reaction.reset()
            super().reset_game()
        def step(self,obs,tools):
            # Continuing an active plan or a verified generated controller takes
            # precedence. Never restart an operation after a safety fallback.
            r=self.reaction
            # The released outer layer already respects a pending turn. Protect
            # one accepted skill reply until the next decision, then restore
            # the exact former value before any turn logic can see it.
            if self._prior_hold is not None:
                self.turn_hold=self._prior_hold
                self._prior_hold=None
            if 'engine_only' not in features and not getattr(getattr(self,'ctl',None),'on',False):
                try:
                    reply=r.step(obs)
                except Exception as exc:
                    r.stats['play_errors']+=1
                    r.stats['error_kind']=type(exc).__name__
                    r.op=None
                    reply=None
                if 'consult' in features:
                    try:
                        if reply is not None and r.op not in ('practice','choose'):
                            if r.review is None:
                                from play_review import Review
                                r.review=Review(e.MANAGER,obs.info,r.stats,obs.elapsed_s)
                            if r.review.step(obs,reply):
                                r.op=None
                                r.stats['handoff']=obs.frame
                                reply=None
                        elif r.review is not None:r.review.close()
                    except Exception as exc:
                        r.stats['review_issue']=type(exc).__name__
                        if r.review is not None:r.review.close()
                if reply is not None:
                    self._called=self._success=True
                    self.last_action=self.mode=r.op
                    r.stats['offers']+=1
                    if guard:
                        self._prior_hold=bool(self.turn_hold)
                        self.turn_hold=True
                    return reply
            r.stats['passes']+=1
            if 'check_input' not in features:return super().step(obs,tools)
            from command_effect import Unchanged
            monitor=getattr(self,'_no_effect',None)
            active=getattr(self,'ctl',None)
            if active is not None and active.on and monitor is not None and monitor.pause(obs):
                self._ctl_stop('No key press, button press or pointer movement for 12 seconds. Recheck the screen and controls.',obs.elapsed_s)
                r.stats['unresponsive']=r.stats.get('unresponsive',0)+1
                r.stats['latest_pause']=int(obs.frame)
                monitor=None
            a=super().step(obs,tools)
            if getattr(self,'mode','')=='ctl':
                if monitor is None:
                    monitor=Unchanged()
                    monitor.active(obs.elapsed_s,obs.held or {})
                monitor.record(obs.elapsed_s,a,obs.held or {})
                self._no_effect=monitor
            else:self._no_effect=None
            return a
    if 'opening_hints' in features:
        from .opening_lesson import inform
        Supported=inform(Supported)
    if 'palette' in features:
        from visual_palette import install as colors
        Supported=colors(e,Supported)
    if 'tap' in features:
        from motion_offer import integrate as apply_taps
        Supported=apply_taps(Supported)
    if 'panel' in features:
        from read_panel import integrate
        Supported=integrate(Supported,path,'coach_only' not in features)
    if 'remember' in features:
        from keep_program import incorporate
        Supported=incorporate(Supported,path,'silent' not in features)
    if 'focus' in features:
        from .screen_extent import install as center
        Supported=center(e,Supported)
    if 'activity' in features:
        from local_activity import install as notice
        Supported=notice(e,Supported)
    if 'parallel' in features:
        from parallel_press import install as pair
        Supported=pair(e,Supported)
    if 'one_entry' in features:
        from single_entry import attach
        attach(e,'step_open' in features)
    if 'active_start' in features:
        from .active_start import attach as active_opening
        active_opening(e)
    if 'entry_limit'in features:
        from .entry_budget import attach as bound_opening
        bound_opening(e)
    if 'next_turn' in features:
        from advance_turn import attach as take_turn
        Supported=take_turn(e,Supported)
    if 'again_key' in features:
        from again_key import install as recall_key
        recall_key(e)
    if 'known_motion' in features:
        from observed_body import bind as identify_steering
        Supported=identify_steering(e,Supported)
    if 'visual_self' in features:
        from avatar_role import bind as select_avatar
        Supported=select_avatar(e,Supported,'colored_self'in features)
    if 'analogy' in features:
        from play_examples import attach as analogies
        Supported=analogies(e,Supported)
    if 'short_player' in features:
        from short_player import attach as test_program
        Supported=test_program(e,Supported)
    if 'key_prompt' in features:
        from .control_language import bind as limit_language
        Supported=limit_language(e,Supported,'key_coach' in features)
    if 'fresh_read' in features:
        from fresh_read import attach as reconsider
        Supported=reconsider(Supported)
    if 'lateral' in features:
        from horizontal_timing import attach as movement_time
        Supported=movement_time(Supported,e,'yield_lateral' in features)
    if 'short_motion' in features:
        from short_motion import attach as close_pair
        Supported=close_pair(Supported,e)
    if 'arrows' in features:
        from motion_marks import attach as show_motion
        Supported=show_motion(Supported)
    if 'fit_location' in features:
        from use_calibration import attach as learn_motion
        Supported=learn_motion(e,Supported,'ongoing' in features)
    if 'fit_option' in features:
        from skill_tuning import attach as learn_option
        Supported=learn_option(Supported,path,'ongoing' in features)
    if 'scope_inputs' in features:
        from .command_scope import install as scoped_control
        Supported=scoped_control(e,Supported,'respond_during_plan' in features)
    if 'intentional_tap'in features:
        from intentional_tap import attach as separate_presses
        separate_presses(e)
    if 'need_response'in features:
        from point_query import attach as add_lookup
        Supported=add_lookup(e,Supported,'point_search'in features)
    if 'respond_during_plan' in features:
        from control_tempo import attach as use_tempo
        Supported=use_tempo(e,Supported)
    if 'usable_commands'in features:
        from usable_commands import bind as focus_choices
        Supported=focus_choices(e,Supported)
    e.MODEL_AGENT=Supported
