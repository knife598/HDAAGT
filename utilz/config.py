"""Configuration validation for the continuous-coordinate model."""
import math

import yaml

from utilz.csv_input import csv_columns, feature_columns
from utilz.layout import resolve


INFERENCE_MODULES = (
    'motion_residual', 'graph_attention', 'front_vehicle_edge',
    'vehicle_type_input', 'lane_input', 'signal_input', 'first_car_input',
    'queue_startup_model', 'startup_gate', 'green_start', 'green_lateral_damping',
    'red_release_guard', 'follower_delay', 'lane_routes',
)


def categorical_fields(config):
    fields = list(zip(config['Traffic_indx'], config['trf_embedding_dict_size']))
    if 'signal_by_zone' in config:
        fields = [(index, size) for index, size in fields if index not in (5, 6)]
    if 'agent_type_vocab_size' in config:
        fields.append((7, int(config['agent_type_vocab_size'])))
    if config.get('lane_feature'):
        fields.append((feature_columns(config).index('Lane'), 3))
    return fields


def load_config(path):
    with open(path, encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    prepare_config(config)
    return config


def prepare_config(config):
    validate_output(config)
    modules = config.get('inference_modules', {})
    if not isinstance(modules, dict) or any(
            key not in INFERENCE_MODULES or type(value) is not bool for key, value in modules.items()):
        raise ValueError('inference_modules must map known module names to true or false')
    if config.get('Train') and not all(modules.values()):
        raise ValueError('inference_modules switches are for evaluation and prediction')
    if config.get('prediction_mode', 'absolute') not in ('absolute', 'motion_residual', 'motion_aligned'):
        raise ValueError('prediction_mode must be absolute, motion_residual, or motion_aligned')
    if config.get('split_mode', 'random_blocks') not in ('random_blocks', 'chronological_disjoint'):
        raise ValueError('split_mode must be random_blocks or chronological_disjoint')
    stationary_keys = ('stationary_history_radius_m', 'stationary_prediction_radius_m')
    if any(key in config for key in stationary_keys):
        for key in stationary_keys:
            value = float(config.get(key, 0.0))
            if not math.isfinite(value) or value <= 0:
                raise ValueError('both stationary radii must be finite and positive')
    if 'fde_loss_weight' in config:
        weight = float(config['fde_loss_weight'])
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('fde_loss_weight must be finite and nonnegative')
    if 'startup_no_event_logit_bias' in config:
        bias = float(config['startup_no_event_logit_bias'])
        if not math.isfinite(bias):
            raise ValueError('startup_no_event_logit_bias must be finite')
    for name in ('frame_rate_hz', 'coordinate_scale_m', 'adjacency_scale_m', 'smooth_l1_beta_m'):
        value = float(config[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError('%s must be finite and positive' % name)
    origin = config['coordinate_origin_m']
    if len(origin) != 2 or not all(math.isfinite(float(value)) for value in origin):
        raise ValueError('coordinate_origin_m must contain two finite meter coordinates')
    for name in ('sl', 'future', 'dwn_smple', 'sw', 'sn', 'Nnodes'):
        if int(config[name]) != config[name] or int(config[name]) <= 0:
            raise ValueError('%s must be a positive integer' % name)
    if config['sl'] != config['future'] or config['sl'] % config['dwn_smple']:
        raise ValueError('sl and future must be equal and divisible by dwn_smple')
    if config['sl'] // config['dwn_smple'] < 4:
        raise ValueError('at least four sampled history steps are required')
    if 'queue_baseline_checkpoint' in config:
        weight = float(config.get('queue_startup_weight', 0.0))
        if not 0 < weight <= 1:
            raise ValueError('queue_startup_weight must be greater than zero and at most one')
        if (not config.get('startup_prediction') or config.get('Train')
                or 'stationary_history_radius_m' in config):
            raise ValueError('queue_baseline_checkpoint requires startup-only inference configuration')
    if 'queue_reaction_delay_s' in config:
        delay = float(config['queue_reaction_delay_s'])
        sample_interval = int(config['dwn_smple']) / float(config['frame_rate_hz'])
        if 'queue_baseline_checkpoint' not in config or not math.isfinite(delay) or delay < sample_interval:
            raise ValueError('queue_reaction_delay_s requires queue inference and at least one sampled step')
    if 'lane_routes' in config:
        routes = config['lane_routes']
        if (not config.get('lane_feature') or not config.get('queue_geometry')
                or not isinstance(routes, dict)
                or not isinstance(routes.get('path'), str) or not routes['path'].strip()
                or not 0 < float(routes.get('weight', 0)) <= 1):
            raise ValueError('lane_routes requires lane features, a route file path and a weight in (0, 1]')
    if 'queue_red_guard_margin_s' in config:
        margin = float(config['queue_red_guard_margin_s'])
        if (not config.get('signal_phase_only') or 'queue_baseline_checkpoint' not in config
                or not math.isfinite(margin) or margin < 0):
            raise ValueError('queue_red_guard_margin_s requires phase-only queue inference and a nonnegative margin')
        config['queue_red_guard_margin_s'] = margin
    if 'queue_green_profile' in config:
        profile = config['queue_green_profile']
        if 'queue_baseline_checkpoint' not in config or not config.get('signal_phase_only'):
            raise ValueError('queue_green_profile requires queue inference using observed phases')
        delays = profile['delay_steps_by_light']
        if set(delays) != set(config['signal_by_zone'].values()) or any(
                len(steps) < 3 or any(type(step) is not int or step < 0 for step in steps)
                or steps != sorted(steps) for steps in delays.values()):
            raise ValueError('each light must have at least three sorted nonnegative startup delays')
        expected_keys = ('reaction_tail_fraction', 'creeping_speed_mps', 'creeping_correction_boost',
                         'stationary_damping_weight')
        expected_launch = any(key in profile for key in expected_keys)
        if expected_launch and not all(key in profile for key in expected_keys):
            raise ValueError('queue_green_profile requires all expected launch settings')
        fractions = ('correction_weight',)
        if expected_launch:
            fractions += ('reaction_tail_fraction', 'creeping_correction_boost', 'stationary_damping_weight')
        else:
            fractions += ('remaining_delay_quantile',)
        for key in fractions:
            if not 0 <= float(profile[key]) <= 1:
                raise ValueError('queue_green_profile %s must lie between zero and one' % key)
        if expected_launch and (float(profile['reaction_tail_fraction']) >= 1
                                or float(profile['correction_weight']) + float(profile['creeping_correction_boost']) > 1):
            raise ValueError('expected launch requires a nonempty delay tail and a correction weight at most one')
        speeds = ('initial_speed_mps', 'acceleration_mps2')
        if expected_launch:
            speeds += ('creeping_speed_mps',)
        if 'lateral_damping_distance_m' in profile:
            radius = float(profile['lateral_damping_distance_m'])
            if not expected_launch or not math.isfinite(radius) or radius <= 0:
                raise ValueError('lateral_damping_distance_m requires expected launch and a positive distance')
        for key in speeds:
            value = float(profile[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError('queue_green_profile %s must be finite and nonnegative' % key)
    validate_motion_baseline(config)
    if config['xy_indx'] != [0, 1] or config['Traffic_indx'] != [2, 3, 4, 5, 6]:
        raise ValueError('expected two coordinate channels followed by Zone and four light channels')
    if 'agent_type_vocab_size' in config:
        vocab_size = config['agent_type_vocab_size']
        if config.get('prediction_mode') != 'motion_aligned':
            raise ValueError('agent_type_vocab_size requires motion_aligned prediction')
        if type(vocab_size) is not int or vocab_size < 2:
            raise ValueError('agent_type_vocab_size must be an integer of at least 2')
    fields = feature_columns(config)
    csv_columns(config)
    lane_feature = config.get('lane_feature', False)
    graph_attention = config.get('graph_attention', False)
    if type(lane_feature) is not bool or type(graph_attention) is not bool:
        raise ValueError('lane_feature and graph_attention must be booleans')
    if graph_attention and (config.get('prediction_mode') != 'motion_aligned' or not lane_feature):
        raise ValueError('graph_attention requires motion_aligned prediction and lane_feature')
    if lane_feature:
        config['lane_feature_index'] = feature_columns(config).index('Lane')
    if 'signal_by_zone' in config:
        config['first_car_index'] = feature_columns(config).index('FirstCar')
    startup_prediction = config.get('startup_prediction', False)
    if type(startup_prediction) is not bool:
        raise ValueError('startup_prediction must be a boolean')
    if startup_prediction and not (lane_feature and graph_attention and 'signal_by_zone' in config):
        raise ValueError('startup_prediction requires lane, signal, and graph features')
    signal_phase_only = config.get('signal_phase_only', False)
    if type(signal_phase_only) is not bool:
        raise ValueError('signal_phase_only must be a boolean')
    if signal_phase_only and ('signal_by_zone' not in config or graph_attention is False):
        raise ValueError('signal_phase_only requires graph_attention and signal_by_zone')
    if signal_phase_only and config.get('signal_countdown_as_state'):
        raise ValueError('signal_phase_only cannot be combined with signal_countdown_as_state')
    if startup_prediction:
        for name in ('startup_loss_weight', 'startup_no_event_weight', 'startup_stop_speed_mps',
                     'startup_move_speed_mps', 'queue_wait_distance_m', 'queue_edge_gap_m'):
            value = float(config[name])
            if not math.isfinite(value) or value <= 0:
                raise ValueError('%s must be finite and positive' % name)
        geometry = config.get('queue_geometry')
        if not isinstance(geometry, dict) or set(geometry) != set(config['signal_by_zone']):
            raise ValueError('queue_geometry must define one stop-line frame for each signalized approach')
        for values in geometry.values():
            if len(values) != 4 or not all(math.isfinite(float(value)) for value in values):
                raise ValueError('queue_geometry values must be [stop_x, stop_y, upstream_x, upstream_y]')
        if config['dwn_smple'] != 1:
            raise ValueError('startup supervision currently requires one-row-per-frame sampling')
    countdown_as_state = config.get('signal_countdown_as_state', False)
    if type(countdown_as_state) is not bool:
        raise ValueError('signal_countdown_as_state must be a boolean')
    if countdown_as_state and 'signal_by_zone' in config:
        raise ValueError('signal_by_zone needs countdown seconds directly')
    if 'csv_columns' not in config and 'Headers' in config and 'Columns_to_keep' in config:
        header = config['Headers']
        expected = [header.index(field) for field in fields]
        if config['Columns_to_keep'] != expected:
            raise ValueError('Columns_to_keep must match required raw columns %s' % expected)
    if len(config['trf_embedding_dim']) != 5 or len(config['trf_embedding_dict_size']) != 5:
        raise ValueError('five traffic feature embeddings are required')
    if 'signal_by_zone' in config:
        mapping = config['signal_by_zone']
        if config.get('prediction_mode') != 'motion_aligned':
            raise ValueError('signal_by_zone requires motion_aligned prediction')
        if not isinstance(mapping, dict) or not mapping or any(
            type(zone) is not int or not 1 <= zone < config['trf_embedding_dict_size'][0]
            or type(light) is not int or light not in (1, 2)
            for zone, light in mapping.items()
        ):
            raise ValueError('signal_by_zone must map valid positive zones to light 1 or 2')
    if 2 * config['hidden_size'] <= sum(config['trf_embedding_dim']):
        raise ValueError('traffic embeddings must leave room for continuous features')
    if config['hidden_size'] % config['num_heads']:
        raise ValueError('hidden_size must be divisible by num_heads')
    config['NFeatures'] = len(fields)
    config['output_size'] = 2
    resolve(config)


def validate_motion_baseline(config):
    baseline = config.get('motion_baseline', 'constant_velocity')
    if baseline not in ('constant_velocity', 'damped_arc'):
        raise ValueError('motion_baseline must be constant_velocity or damped_arc')
    if baseline == 'damped_arc' and (config.get('prediction_mode') != 'motion_aligned'
                                     or config['sl'] // config['dwn_smple'] < 7):
        raise ValueError('damped_arc requires motion_aligned and seven sampled history steps')


def model_signature(config):
    keys = ('hidden_size', 'num_heads', 'Nnodes', 'xy_indx', 'Traffic_indx',
            'trf_embedding_dim', 'trf_embedding_dict_size', 'Linear_indx',
            'coordinate_origin_m', 'coordinate_scale_m', 'frame_rate_hz',
            'sl', 'future', 'dwn_smple', 'use_kinematics', 'use_road_state',
            'adjacency_scale_m', 'input_size', 'dropout', 'stop_speed_mps',
            'zone_speed_scale_mps', 'near_radius_m', 'zone_count_scale',
            'near_count_scale', 'age_scale_s')
    signature = {key: config.get(key) for key in keys}
    if config.get('prediction_mode', 'absolute') != 'absolute':
        signature['prediction_mode'] = config['prediction_mode']
    if 'agent_type_vocab_size' in config:
        signature['agent_type_vocab_size'] = config['agent_type_vocab_size']
    if 'signal_by_zone' in config:
        signature['signal_by_zone'] = config['signal_by_zone']
    for key in ('lane_feature', 'graph_attention', 'startup_prediction'):
        if config.get(key):
            signature[key] = True
    if config.get('signal_phase_only'):
        signature['signal_phase_only'] = True
    if config.get('startup_prediction'):
        for key in ('startup_loss_weight', 'startup_no_event_weight', 'startup_stop_speed_mps',
                    'startup_move_speed_mps', 'queue_wait_distance_m',
                    'queue_edge_gap_m', 'queue_geometry'):
            signature[key] = config.get(key)
    if config.get('motion_baseline', 'constant_velocity') != 'constant_velocity':
        signature['motion_baseline'] = config['motion_baseline']
    if config.get('output_mode', 'regression') == 'gmm':
        signature['output_mode'] = 'gmm'
        signature['gmm_components'] = config['gmm_components']
    return signature


def validate_output(config):
    mode = config.get('output_mode', 'regression')
    if mode not in ('regression', 'gmm'):
        raise ValueError('continuous main supports output_mode regression or gmm')
    if mode != 'gmm':
        return
    if config.get('prediction_mode') not in ('motion_residual', 'motion_aligned'):
        raise ValueError('GMM requires a motion_residual or motion_aligned backbone')
    components = config.setdefault('gmm_components', 3)
    if type(components) is not int or components < 1:
        raise ValueError('gmm_components must be a positive integer')
    supported = ('gmm_nll', 'gmm_wta', 'gmm_dad', 'gmm_mtr', 'gmm_nll_wta')
    if config.setdefault('loss_type', 'gmm_nll') not in supported:
        raise ValueError('GMM loss_type must be one of %s' % (supported,))
    if config.get('decode_mode', 'top1') not in ('top1', 'mixture'):
        raise ValueError('GMM decode_mode must be top1 or mixture')
    low = float(config.get('gmm_log_std_min', -1.0))
    high = float(config.get('gmm_log_std_max', 2.0))
    if not math.isfinite(low) or not math.isfinite(high) or not -15 <= low < high <= 15:
        raise ValueError('GMM log scales must satisfy -15 <= min < max <= 15')
    for key, default in (('gmm_residual_clip', 20.0), ('gmm_dad_tau', 1.0),
                         ('gmm_mtr_tau', 1.0), ('loss_time_weight_end', 15.0)):
        value = float(config.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError('%s must be finite and positive' % key)
    for key in ('gmm_wta_weight', 'gmm_dad_weight', 'gmm_dad_weight_ce',
                'gmm_mtr_ce_weight', 'gmm_nll_wta_weight'):
        value = float(config.get(key, 1.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError('%s must be finite and nonnegative' % key)
    if not math.isfinite(float(config.get('gmm_entropy_weight', 0.0))):
        raise ValueError('gmm_entropy_weight must be finite')
    if config.get('loss_time_weight', 'uniform') not in ('uniform', 'ramp', 'quad', 'cubic'):
        raise ValueError('unsupported loss_time_weight')
    if config.get('select_metric', 'loss') not in ('loss', 'ade', 'fde'):
        raise ValueError('select_metric must be loss, ade or fde')
