"""Each variant defines what is available, independently of the game.
Only the original briefing and current observations select a live operation.
"""
BUNDLES={
    'viewport':{'icons','split','arc'},
    'panorama':{'icons','split','arc','cue'},
    'vista':{'icons','split','cue'},
    'portrait':{'icons','split','arc','cue','identity'},
    'gallery':{'icons','split','arc','cue','glossary'},
    'unchanged':{'icons','split','arc','cue','check_input'},
    'compareview':{'icons','split','arc','cue','feedback'},
    'exchange':{'icons','split','arc','cue','identity','interface','priority','roam'},
    'choice':{'icons','split','arc','cue','identity','interface','priority','roam','available','burst'},
    'arrangement':{'icons','split','arc','cue','identity','interface','priority','roam','available','burst','arrangement'},
    'studio':{'icons','split','arc','cue','identity','interface'},
    'workshop':{'icons','split','arc','cue','interface'},
    'outlook':{'icons','split','arc','cue','format'},
}
BUNDLES['flight']=BUNDLES['arrangement']|{'flight'}
BUNDLES['continuity']=BUNDLES['flight']|{'continuity'}
BUNDLES['evidence']={'evidence','engine_only'}
BUNDLES['guidedplay']=BUNDLES['flight']|{'evidence'}
BUNDLES['readouts']={'engine_only','panel'}
BUNDLES['panelcoach']={'engine_only','panel','coach_only'}
BUNDLES['assisted']=BUNDLES['continuity']|{'panel'}
BUNDLES['remember']={'engine_only','remember'}
BUNDLES['silent']={'engine_only','remember','silent'}
BUNDLES['board']={'board'}
BUNDLES['pigment']={'palette','engine_only'}
BUNDLES['tap']={'engine_only','tap'}
BUNDLES['motion']={'attempt','tap'}
BUNDLES['steady']=BUNDLES['continuity']|{'attempt','tap'}
BUNDLES['consult']=BUNDLES['continuity']|{'consult'}
BUNDLES['assess']=BUNDLES['steady']|{'consult'}
BUNDLES['review']=BUNDLES['continuity']|{'remember'}
BUNDLES['centered']={'engine_only','focus'}
BUNDLES['activity']={'engine_only','activity'}
BUNDLES['scope']={'engine_only','activity','focus'}
BUNDLES['paired']={'engine_only','parallel'}
BUNDLES['enter']={'attempt','tap','one_entry'}
BUNDLES['smooth']=BUNDLES['assess']|{'one_entry'}
BUNDLES['stride']=BUNDLES['consult']|{'one_entry','step_open'}
BUNDLES['rhythm']=BUNDLES['stride']|{'tap'}
BUNDLES['linked']={'board','linked'}
BUNDLES['literal']=BUNDLES['linked']|{'literal'}
BUNDLES['volley']=BUNDLES['rhythm']|{'incoming'}
BUNDLES['advance']={'engine_only','next_turn'}
BUNDLES['returning']={'engine_only','again_key'}
BUNDLES['early']={'engine_only','short_player'}
BUNDLES['tour']=BUNDLES['rhythm']|{'drive','travel'}
BUNDLES['lessons']={'engine_only','analogy'}
BUNDLES['avatar']={'engine_only','visual_self'}
BUNDLES['imprint']=BUNDLES['avatar']|{'colored_self'}
BUNDLES['turnabout']=BUNDLES['tour']|{'next_turn','again_key'}
BUNDLES['caption']={'entry_gate','engine_only'}
BUNDLES['beacon']=BUNDLES['turnabout']|{'entry_gate'}
BUNDLES['target']=BUNDLES['beacon']|{'track_target'}
BUNDLES['lead']=BUNDLES['target']|{'forecast_target'}
BUNDLES['rematch']=BUNDLES['lead']|{'later_click'}
BUNDLES['keyprompt']={'engine_only','key_prompt'}
BUNDLES['keybrief']=BUNDLES['keyprompt']|{'key_coach'}
BUNDLES['pulsewidth']={'engine_only','lateral'}
BUNDLES['active']={'engine_only','active_start'}
BUNDLES['dawn']=BUNDLES['continuity']|{'active_start','entry_gate'}
BUNDLES['trail']=BUNDLES['dawn']|{'lane','approach_law'}
BUNDLES['harbor']=BUNDLES['trail']|{'approach','across'}
BUNDLES['mapaim']=BUNDLES['harbor']|{'mapaim'}
BUNDLES['pathrank']=BUNDLES['harbor']|{'ranker'}
BUNDLES['reef']=BUNDLES['harbor']|{'mapaim','ranker'}
BUNDLES['resume']=BUNDLES['reef']|{'resume'}
BUNDLES['reenter']=BUNDLES['resume']|{'entry_memory'}
BUNDLES['payload']=BUNDLES['reenter']|{'object_capacity'}
BUNDLES['build']=BUNDLES['payload']|{'construction'}
BUNDLES['scroll']=BUNDLES['payload']|{'camera'}
BUNDLES['feedback']=BUNDLES['build']|{'cell_moves','advance_budget','explicit_replay'}
BUNDLES['observed']=BUNDLES['feedback']|{'camera'}
BUNDLES['arcadeflight']=BUNDLES['feedback']|{'keyboard_ship'}
BUNDLES['spring']=BUNDLES['arcadeflight']|{'keep_active','runway'}
BUNDLES['tack']=BUNDLES['spring']|{'recheck_keys','recover_motion','relearn_speed'}
BUNDLES['bearing']=BUNDLES['tack']|{'key_meaning','relearn_in_place'}
BUNDLES['described']=BUNDLES['bearing']|{'visible_traits'}
BUNDLES['outline']=BUNDLES['described']|{'size_evidence'}
BUNDLES['passage']=BUNDLES['outline']|{'reaction_margin'}
BUNDLES['traffic']=BUNDLES['passage']|{'overlapping_flow'}
BUNDLES['tutorial']=BUNDLES['passage']|{'opening_hints'}
BUNDLES['switches']=BUNDLES['tutorial']|{'on_off'}
BUNDLES['outcome']=BUNDLES['switches']|{'two_labels'}
BUNDLES['ordered']=BUNDLES['outcome']|{'calibrate_row'}
BUNDLES['who_moves']={'engine_only','known_motion'}
BUNDLES['protected']=BUNDLES['ordered']|{'line_of_fire'}
BUNDLES['confirmed']=BUNDLES['ordered']|{'known_motion'}
BUNDLES['sail']=BUNDLES['tack']|{'predict_threat'}
BUNDLES['arcadeeffects']=BUNDLES['arcadeflight']|{'screen_effects'}
BUNDLES['activeview']=BUNDLES['active']|{'activity','focus'}
BUNDLES['shortmotion']={'engine_only','short_motion'}
BUNDLES['direction']=BUNDLES['shortmotion']|{'arrows'}
BUNDLES['warmup']={'engine_only','fit_location'}
BUNDLES['ongoing']=BUNDLES['warmup']|{'ongoing'}
BUNDLES['openinglab']={'engine_only','fit_option'}
BUNDLES['practicelab']=BUNDLES['openinglab']|{'ongoing'}
BUNDLES['reversal']={'engine_only','lateral','yield_lateral'}
BUNDLES['independent']={'engine_only','fresh_read'}
BUNDLES['reconsider']=BUNDLES['keybrief']|{'fresh_read'}
BUNDLES['rematchbase']=BUNDLES['beacon']|{'later_click'}
BUNDLES['watch']=BUNDLES['consult']|{'entry_gate','track_target','forecast_target','later_click'}
def components(variant):
    if variant in BUNDLES:return frozenset(BUNDLES[variant])
    items=set()
    if variant in ('signal','relayroles'):items.update(('cue','format'))
    if variant=='circular':items.add('arc')
    if variant=='outlines':items.add('split')
    if variant in ('icons','screenroles','relayroles','outlines'):items.add('icons')
    return frozenset(items)

def modules(variant):
    p=components(variant)
    found=[]
    if p.intersection(('attempt','tap','one_entry')):found.extend('action_landmarks motion_patterns landmark_course motion_offer'.split())
    if 'construction'in p:found.extend('hover_catalog build_order placement_use road_layout spending wave_budget'.split())
    if 'cell_moves'in p:found.extend('grid_cells ready_meter step_board'.split())
    if 'keep_active'in p:found.append('live_click')
    if 'visible_traits' in p:found.extend('trait_player visible_traits matched_parts reading_window'.split())
    if 'runway'in p:found.extend('runway_offer runway jump_effect play_bounds compact_mark palette_lock ledge_view ledge_drive'.split())
    if 'recover_motion' in p:found.extend(['repeat_motion','key_wakeup'])
    if 'key_meaning' in p:found.append('control_effects')
    if 'relearn_speed' in p:found.append('field_body')
    if 'reaction_margin' in p:found.extend(['side_clearance','group_motion'])
    if 'opening_hints' in p:found.extend(['lesson_text','opening_lesson'])
    if 'predict_threat' in p or 'on_off'in p:found.append('flight_vectors')
    if 'on_off'in p:found.extend('switch_move toggle_panel follow_part contrast_parts panel_limits'.split())
    if 'keyboard_ship'in p:found.extend('control_language attack_controls flight_objects flight_identity flight_screen prompt_effects visible_totals'.split())
    if 'camera'in p:found.extend('scroll_ahead scroll_aim ray_forecast'.split())
    if 'mapaim' in p:found.extend('map_pointer panel_targets lead_tool aim_objects'.split())
    if 'ranker' in p:found.extend('rank_live route_candidates steering_core steering_live patch_centres episode_palette coast_tracks'.split())
    if 'lane' in p:found.extend('lane_offer lane_control moving_family visible_parts first_response safe_corridor seen_traffic evasion_moves'.split())
    if 'approach_law' in p:found.extend('travel_with_response control_law pickup_state retry_lesson'.split())
    if p.intersection(('approach','across')):found.extend('body_response screen_extent'.split())
    if 'across' in p:found.extend('go_through moving_lanes'.split())
    if 'approach' in p:found.extend('close_action arrive'.split())
    if 'track_target' in p:found.extend(['aim_objects','mobile_aim'])
    if 'entry_gate' in p:found.extend(['screen_text','entry_control'])
    if 'later_click' in p:found.append('play_again')
    if 'resume' in p:found.extend(['resume_play','play_again','control_language'])
    if 'two_labels'in p:found.extend(['replay_caption','read_ending'])
    if 'line_of_fire'in p:found.extend('impact_points aim_objects piece_language intercept_motion ranged_offer'.split())
    if 'calibrate_row'in p:found.extend('choice_alignment ordered_catch ordered_option'.split())
    if 'known_motion'in p:found.extend(('observed_body point_body motion_reliability body_evidence '
        'discover_actor first_response key_events verified_actor verified_memory actor_appearance '
        'pulse_identity physical_subject co_moving visible_parts controlled_motion controlled_parts').split())
    if 'entry_memory' in p:found.append('return_path')
    if 'object_capacity' in p:found.extend(['lost_piece','choose_effect','contact_effects'])
    if 'active_start' in p:found.append('active_start')
    if 'short_motion' in p:found.append('short_motion')
    if 'arrows'in p:found.append('motion_marks')
    if 'fit_location'in p:found.extend(['online_control','use_calibration'])
    if 'fit_option'in p:found.extend('skill_tuning parallel_press screen_text visible_totals screen_watch'.split())
    if 'lateral' in p:found.append('horizontal_timing')
    if 'key_prompt' in p:found.append('control_language')
    if 'fresh_read'in p:found.extend(['control_language','fresh_read'])
    if 'colored_self'in p:found.append('distinct_mark')
    if 'visual_self' in p:found.extend(['avatar_patch','avatar_role'])
    if 'analogy' in p:found.append('play_examples')
    if 'drive' in p:found.extend('road_actuator steering_view steering_course steering_pose steering_rally sight_line pavement road_reader'.split())
    if 'incoming' in p:found.extend(['aim_objects','incoming_targets'])
    if 'consult' in p:found.append('play_review')
    if 'next_turn' in p:found.append('advance_turn')
    if 'short_player' in p:found.append('short_player')
    if 'again_key' in p:found.append('again_key')
    if 'focus' in p:found.append('screen_extent')
    if 'activity' in p:found.append('local_activity')
    if 'parallel' in p:found.append('parallel_press')
    if 'one_entry' in p:found.append('single_entry')
    if 'palette' in p:found.append('visual_palette')
    if 'board' in p:found.extend(['ui_regions','choice_board'])
    if 'linked' in p:found.append('linked_choices')
    if 'panel'in p:found.extend(['screen_text','visible_totals','read_panel'])
    if 'remember'in p:found.extend('screen_text visible_totals screen_watch keep_program'.split())
    if 'arc' in p:found.extend('track_offer ring_round ring_route ring_scene circular_action ring_control arrival_model focus_error aim_objects'.split())
    if 'evidence' in p:found.extend(['input_receipts','interaction_memory'])
    if 'check_input' in p:found.append('command_effect')
    if 'feedback' in p:found.append('match_feedback')
    if 'continuity' in p:found.append('board_transition')
    if 'arrangement' in p:found.extend('layout_geometry layout_actions visual_assignment'.split())
    if 'flight' in p:found.extend('flight_choices flight_offer'.split())
    if 'burst' in p:found.extend('impact_points impact_density approach_window impact_offer'.split())
    if 'glossary' in p:found.append('object_menu')
    if 'cue' in p:found.append('cue_match')
    if 'interface' in p:found.extend('ui_offer ui_actions ui_regions ui_targets zone_coverage panel_binding option_effect aligned_options'.split())
    if 'format' in p:found.append('coach_format')
    if 'icons' in p:found.extend('object_identity move_legal role_offer aim_objects piece_motion piece_policy piece_groups piece_match piece_language visual_legend pass_through responsive_travel'.split())
    if 'split' in p:found.extend(['hud_proposals','separate_samples'])
    return list(dict.fromkeys(found))
