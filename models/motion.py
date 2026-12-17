"""History-conditioned corrections to a constant-velocity trajectory."""
import torch
from torch import nn
from torch.nn import functional as F

from models.modules import DAAG_Layer
from utilz.config import categorical_fields
from utilz.csv_input import feature_columns
from utilz.interactions import queue_relations, waiting_queue_mask
from utilz.multimodal import pack_gmm


def fit_velocity(motion, valid, relative_time, span):
    """Fit a position slope in meters per sampled step."""
    recent = valid & (relative_time >= -span)
    mean_time = (relative_time * recent).sum(dim=1) / recent.sum(dim=1).clamp_min(1)
    centered_time = (relative_time - mean_time[:, None]) * recent
    covariance = (centered_time[..., None] * motion).sum(dim=1)
    variance = centered_time.square().sum(dim=1)
    return covariance / torch.where(variance > 0, variance, 1.0)[..., None]


def damped_arc_correction(local_motion, valid, samples_per_second, future_offsets):
    """Bend the linear forecast using the change in recent observed heading."""
    time = torch.arange(-6, 1, dtype=local_motion.dtype, device=local_motion.device)
    track = local_motion[..., -7:, :]
    observed = valid[..., -7:]
    velocities = []
    for window in (slice(0, 4), slice(4, 7)):
        keep = observed[..., window]
        steps = time[window]
        center = (steps * keep).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True).clamp_min(1)
        offsets = (steps - center) * keep
        velocity = (track[..., window, :] * offsets[..., None]).sum(-2)
        velocities.append(velocity / offsets.square().sum(-1).clamp_min(1)[..., None])
    earlier, recent = velocities
    speed = recent.norm(dim=-1)
    minimum_speed = torch.minimum(speed, earlier.norm(dim=-1)) * samples_per_second
    reliability = ((minimum_speed - 0.8) / 1.8).clamp(0, 1)
    reliability = reliability * (observed[..., -1] & (observed.sum(-1) >= 6))
    cross = earlier[..., 0] * recent[..., 1] - earlier[..., 1] * recent[..., 0]
    dot = (earlier * recent).sum(-1)
    yaw = (torch.atan2(cross, dot) * (samples_per_second / 3.5)).clamp(-1.2, 1.2)
    yaw = yaw.sign() * (yaw.abs() - 0.04).clamp_min(0) * reliability
    heading = torch.atan2(recent[..., 1], recent[..., 0])[..., None]
    time = (future_offsets + 0.5) / samples_per_second
    curved = heading + yaw[..., None] * (-1.4 * torch.expm1(-time / 1.4))
    change = torch.stack((curved.cos() - heading.cos(), curved.sin() - heading.sin()), -1)
    return (speed[..., None, None] * change).cumsum(dim=-2)


class MotionResidualHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        history_steps = config['sl'] // config['dwn_smple']
        future_steps = config['future'] // config['dwn_smple']
        self.aligned = config['prediction_mode'] == 'motion_aligned'
        self.curved_baseline = config.get('motion_baseline') == 'damped_arc'
        self.graph_enabled = config.get('graph_attention', False)
        self.startup_enabled = config.get('startup_prediction', False)
        self.gmm = config.get('output_mode', 'regression') == 'gmm'
        self.components = int(config.get('gmm_components', 3)) if self.gmm else 1
        self.inference_modules = config.get('inference_modules', {})
        self.startup_no_event_logit_bias = float(
            config.get('startup_no_event_logit_bias', 0.0))
        self.samples_per_second = config['frame_rate_hz'] / config['dwn_smple']
        self.adjacency_scale_m = float(config['adjacency_scale_m'])
        self.categorical_fields = categorical_fields(config)
        raw_fields = feature_columns(config)
        self.categorical_switches = {raw_fields.index(field): switch
                                     for field, switch in (('Cls', 'vehicle_type_input'), ('Lane', 'lane_input'))
                                     if field in raw_fields}
        self.traffic_category_count = sum(index < 7 for index, _ in self.categorical_fields)
        self.config_for_interactions = {
            key: config[key] for key in (
                'signal_by_zone', 'lane_feature', 'queue_geometry', 'lane_feature_index',
                'first_car_index', 'trf_embedding_dict_size', 'queue_edge_gap_m',
                'queue_wait_distance_m', 'startup_stop_speed_mps', 'frame_rate_hz',
                'dwn_smple', 'adjacency_scale_m',
            ) if key in config
        }
        self.first_car_index = None
        if 'signal_by_zone' in config:
            self.first_car_index = feature_columns(config).index('FirstCar')
            light_by_zone = torch.zeros(config['trf_embedding_dict_size'][0], dtype=torch.long)
            for zone, light in config['signal_by_zone'].items():
                light_by_zone[zone] = light
            self.register_buffer('light_by_zone', light_by_zone, persistent=False)
        self.coordinate_scale = float(config['coordinate_scale_m'])
        self.register_buffer('coordinate_origin', torch.tensor(config['coordinate_origin_m'], dtype=torch.float32))
        channels = 4 + 3 * history_steps + sum(size for _, size in self.categorical_fields)
        hidden_size = config['hidden_size']
        self.graph_projection = None
        self.graph_attention = None
        self.graph_fusion = None
        self.startup_head = None
        if self.aligned:
            spatial_scales = torch.tensor([5., 12., 25.])
            self.register_buffer('spatial_scales_m', spatial_scales)
            global_motion_size = 4 + 2 * history_steps
            traffic_start = global_motion_size + history_steps
            traffic_count = self.traffic_category_count
            heading_end = traffic_start + sum(size for _, size in self.categorical_fields[:traffic_count]) + 2
            position_start = heading_end + 1 + 2 * history_steps + 6 + 2 * (history_steps - 1)
            position_end = position_start + 4 * spatial_scales.numel()
            channels = position_end + 1 + sum(size for _, size in self.categorical_fields[traffic_count:])
            if self.first_car_index is not None:
                channels += 6
            context_columns = torch.zeros(channels, dtype=torch.bool)
            context_columns[:global_motion_size] = True
            context_columns[traffic_start:heading_end] = True
            context_columns[position_start:position_end] = True
            if self.first_car_index is not None:
                context_columns[-6:] = True
            self.register_buffer('context_columns', context_columns, persistent=False)
            # Reflection reverses only the lateral coordinates in the agent frame.
            lateral_columns = torch.zeros(channels, dtype=torch.bool)
            motion_start = heading_end + 1
            lateral_columns[motion_start + 1:position_start:2] = True
            self.register_buffer('lateral_columns', lateral_columns, persistent=False)
        if self.graph_enabled:
            graph_channels = 2 * hidden_size
            self.graph_projection = nn.Sequential(
                nn.Linear(channels, graph_channels),
                nn.LayerNorm(graph_channels),
                nn.GELU(),
            )
            self.graph_attention = DAAG_Layer(
                in_features=graph_channels,
                out_features=graph_channels,
                n_heads=config['num_heads'],
                n_nodes=config['Nnodes'],
                concat=True,
                dropout=float(config.get('dropout', 0.2)),
            )
            self.graph_fusion = nn.Sequential(
                nn.Linear(channels + graph_channels, channels),
                nn.LayerNorm(channels),
                nn.SiLU(),
            )
        layers = [nn.Linear(channels, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size), nn.SiLU()]
        if self.aligned:
            layers.extend((nn.Linear(hidden_size, hidden_size), nn.SiLU()))
        self.network = nn.Sequential(
            *layers, nn.Linear(hidden_size, 2 * future_steps * self.components))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        if self.gmm:
            self.mode_logits = nn.Linear(channels, self.components)
            self.log_std_head = nn.Linear(channels, 2 * future_steps * self.components)
            nn.init.zeros_(self.mode_logits.weight)
            nn.init.zeros_(self.mode_logits.bias)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.zeros_(self.log_std_head.bias)
            # Distinct initial lateral residuals break the symmetry between modes.
            with torch.no_grad():
                bias = self.network[-1].bias.view(future_steps, self.components, 2)
                if self.components > 1:
                    bias[..., 1] = torch.linspace(-0.2, 0.2, self.components)
        if self.startup_enabled:
            self.startup_head = nn.Sequential(
                nn.LayerNorm(channels),
                nn.Linear(channels, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, future_steps + 1),
            )
        offsets = torch.arange(1, future_steps + 1)
        self.register_buffer('future_offsets', offsets)
        self.register_buffer('correction_scale', 5.0 * (offsets / future_steps).pow(1.5))

    def aligned_features(self, motion, valid, relative_time, velocity, anchor, last_step):
        speed_scale = self.samples_per_second
        short_velocity = fit_velocity(motion, valid, relative_time, span=2) * speed_scale
        long_velocity = fit_velocity(motion, valid, relative_time, span=11) * speed_scale
        speed = torch.linalg.vector_norm(short_velocity, dim=-1, keepdim=True)
        heading = torch.where(speed > 0.35, short_velocity, long_velocity)
        magnitude = torch.linalg.vector_norm(heading, dim=-1, keepdim=True)
        fallback = heading.new_tensor([1., 0.])
        unit = torch.where(magnitude > 0.08, heading / magnitude.clamp_min(0.08), fallback)
        lateral = torch.stack((-unit[..., 1], unit[..., 0]), dim=-1)
        basis = torch.stack((unit, lateral), dim=-1)
        local_motion = motion.transpose(1, 2) @ basis
        velocities = torch.stack((short_velocity, velocity * speed_scale, long_velocity), dim=-2) @ basis
        adjacent_observations = (valid[:, 1:] & valid[:, :-1]).transpose(1, 2)
        local_steps = local_motion.diff(dim=2) * adjacent_observations[..., None]
        position_phase = (anchor - self.coordinate_origin)[..., None] / self.spatial_scales_m
        history_steps = motion.size(1)
        gap = (history_steps - 1 - last_step)[..., None] / history_steps
        features = torch.cat((
            unit, speed / 8.0, (local_motion / 6.0).flatten(2),
            (velocities / 8.0).flatten(2), local_steps.flatten(2),
            position_phase.sin().flatten(2), position_phase.cos().flatten(2), gap,
        ), dim=-1)
        return features, basis, local_motion

    def signal_features(self, scene, valid, last, last_step, history_time):
        zones = scene[..., 2].long()
        light = self.light_by_zone[zones]
        countdown = torch.where(light == 1, scene[..., 5], scene[..., 6])
        mapped = light > 0
        last_light = self.light_by_zone[last[..., 2].long()]
        last_countdown = torch.where(last_light == 1, last[..., 5], last[..., 6])
        last_mapped = last_light > 0
        first_car = last[..., self.first_car_index]

        # Observe a red-to-green change only between valid samples on the
        # same approach. A zero countdown on its own reveals no phase age.
        green_change = (valid[:, :-1] & valid[:, 1:] & mapped[:, 1:]
                        & (zones[:, :-1] == zones[:, 1:])
                        & (zones[:, 1:] == last[..., 2].long()[:, None])
                        & (countdown[:, :-1] > 0) & (countdown[:, 1:] == 0))
        green_step = torch.where(green_change, history_time[1:].view(1, -1, 1), -1).amax(dim=1)
        saw_change = last_mapped & (last_countdown == 0) & (green_step >= 0)
        green_age = torch.where(saw_change, (last_step - green_step) / self.samples_per_second, 0.0)
        signals = torch.stack((
            torch.where(last_mapped, last_countdown / 40.0, 0.0),
            last_mapped,
            saw_change,
            green_age,
        ), dim=-1)
        leader = torch.stack((first_car == 1, first_car >= 0), dim=-1)
        if not self.inference_modules.get('signal_input', True):
            signals = torch.zeros_like(signals)
        if not self.inference_modules.get('first_car_input', True):
            leader = torch.zeros_like(leader)
        return torch.cat((signals[..., :2], leader, signals[..., 2:]), dim=-1)

    def encode(self, scene, valid, adjacency=None):
        """Compute features, an agent-major baseline and the local coordinate basis."""
        batch, history_steps, agents, channels = scene.shape
        history_time = torch.arange(history_steps, device=scene.device)
        last_step = torch.where(valid, history_time.view(1, -1, 1), -1).amax(dim=1)
        gather_indices = last_step.clamp_min(0).view(batch, 1, agents, 1).expand(-1, -1, -1, channels)
        last = scene.gather(1, gather_indices).squeeze(1)
        has_history = last_step >= 0
        last = torch.where(has_history[..., None], last, 0.0)
        anchor = last[..., :2]
        motion = torch.where(valid[..., None], scene[..., :2] - anchor[:, None], 0.0)

        # Fit meters per sampled step to up to six recent history steps.
        relative_time = (history_time.view(1, -1, 1) - last_step[:, None]).to(scene.dtype)
        velocity = fit_velocity(motion, valid, relative_time, span=5)
        elapsed = self.future_offsets.view(1, -1, 1) + history_steps - 1 - last_step[:, None]
        baseline = anchor[:, None] + elapsed[..., None] * velocity[:, None]

        categories = [F.one_hot(last[..., channel].long(), size).to(scene.dtype)
                      for channel, size in self.categorical_fields]
        for index, (channel, _) in enumerate(self.categorical_fields):
            switch = self.categorical_switches.get(channel)
            if switch is not None and not self.inference_modules.get(switch, True):
                categories[index] = torch.zeros_like(categories[index])
        traffic_count = self.traffic_category_count
        coordinates = (anchor - self.coordinate_origin) / self.coordinate_scale
        velocity_feature = velocity * ((self.future_offsets.numel() - 1) / 20.0)
        features = torch.cat((
            coordinates, velocity_feature, (motion / 10.0).transpose(1, 2).flatten(2),
            valid.transpose(1, 2), *categories[:traffic_count],
        ), dim=-1)
        basis = None
        if self.aligned:
            aligned, basis, local_motion = self.aligned_features(
                motion, valid, relative_time, velocity, anchor, last_step)
            features = torch.cat((features, aligned, *categories[traffic_count:]), dim=-1)
        if self.first_car_index is not None:
            signal = self.signal_features(scene, valid, last, last_step, history_time)
            features = torch.cat((features, signal), dim=-1)
        if self.graph_enabled:
            if self.inference_modules.get('graph_attention', True):
                adjacency_now, _ = queue_relations(
                    last, has_history, self.config_for_interactions,
                    include_front=self.inference_modules.get('front_vehicle_edge', True))
                graph_input = self.graph_projection(features).unsqueeze(1)
                social_context = self.graph_attention(graph_input, adjacency_now.unsqueeze(1)).squeeze(1)
            else:
                graph_channels = self.graph_fusion[0].in_features - features.size(-1)
                social_context = features.new_zeros((*features.shape[:-1], graph_channels))
            features = self.graph_fusion(torch.cat((features, social_context), dim=-1))
        baseline = baseline.transpose(1, 2)
        if self.curved_baseline:
            correction = damped_arc_correction(
                local_motion, valid.transpose(1, 2), self.samples_per_second, self.future_offsets)
            baseline = baseline + correction @ basis.mT
        return features, baseline, basis, has_history

    def decode(self, features, baseline, basis):
        """Add the learned correction to an agent-major baseline in world coordinates."""
        if self.gmm:
            correction = self.network(features).view(
                *features.shape[:2], baseline.size(2), self.components, 2)
            if basis is not None:
                correction = torch.einsum('bntkc,bndc->bntkd', correction, basis)
            return (baseline.unsqueeze(-2)
                    + correction * self.correction_scale[None, None, :, None, None])
        correction = self.network(features).reshape_as(baseline)
        if basis is not None:
            correction = correction @ basis.mT
        return baseline + correction * self.correction_scale[:, None]

    def forward(self, scene, valid, adjacency=None, return_startup=False):
        features, baseline, basis, has_history = self.encode(scene, valid, adjacency)
        prediction = baseline
        if self.gmm:
            prediction = baseline.unsqueeze(-2).expand(-1, -1, -1, self.components, -1)
        if self.inference_modules.get('motion_residual', True):
            prediction = self.decode(features, baseline, basis)
        startup_logits = None
        if self.startup_enabled:
            startup_logits = self.startup_head(features)
        if startup_logits is not None and self.inference_modules.get('startup_gate', True):
            waiting = waiting_queue_mask(scene, valid, self.config_for_interactions)
            gate_logits = startup_logits.clone()
            gate_logits[..., -1] += self.startup_no_event_logit_bias
            probabilities = gate_logits.softmax(dim=-1)[..., :-1]
            gate = probabilities.cumsum(dim=-1)
            gate = torch.where(waiting[..., None], gate, torch.ones_like(gate))
            anchor = scene[:, -1, :, :2]
            if self.gmm:
                anchor = anchor[:, :, None, None]
                prediction = anchor + gate[..., None, None] * (prediction - anchor)
            else:
                prediction = anchor[:, :, None] + gate[..., None] * (prediction - anchor[:, :, None])
        prediction = prediction.transpose(1, 2)
        if self.gmm:
            prediction = torch.where(has_history[:, None, :, None, None], prediction, 0.0)
            logits = self.mode_logits(features)[:, None].expand(-1, prediction.size(1), -1, -1)
            log_std = self.log_std_head(features).view(
                features.size(0), features.size(1), prediction.size(1), self.components, 2)
            log_std = log_std.transpose(1, 2)
            prediction = pack_gmm(logits, prediction, log_std)
        else:
            prediction = torch.where(has_history[:, None, :, None], prediction, 0.0)
        if return_startup:
            if startup_logits is None:
                raise ValueError('return_startup requires startup_prediction=true')
            return prediction, startup_logits
        return prediction
