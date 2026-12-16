"""Censored discrete-time startup targets from observed future trajectories."""
import torch

from utilz.interactions import waiting_queue_mask


def sustained_start_step(anchor, future, pair_valid, distance_threshold):
    """Return the first of two moving steps, or the horizon if no start is observed."""
    position = torch.cat((anchor[:, None], future), dim=1)
    moving = (position.diff(dim=1).norm(dim=-1) >= distance_threshold) & pair_valid
    sustained = moving[:, :-1] & moving[:, 1:]
    return torch.where(sustained.any(dim=1), sustained.long().argmax(dim=1), future.size(1))


class FirstCarLaunch(torch.nn.Module):
    """Estimate remaining reaction time for a stopped leader after observed green."""

    def __init__(self, config):
        super().__init__()
        profile = config['queue_green_profile']
        self.inference_modules = config.get('inference_modules', {})
        self.groups = {light: [zone for zone, lamp in config['signal_by_zone'].items() if lamp == light]
                       for light in profile['delay_steps_by_light']}
        for light, values in profile['delay_steps_by_light'].items():
            self.register_buffer(f'delays_{light}', torch.tensor(values, dtype=torch.long))
        self.geometry = config['queue_geometry']
        self.dt = config['dwn_smple'] / config['frame_rate_hz']
        self.tail_fraction = float(profile['reaction_tail_fraction']) if 'reaction_tail_fraction' in profile else None
        self.quantile = float(profile.get('remaining_delay_quantile', 0.0))
        self.weight = float(profile['correction_weight'])
        self.initial_speed = float(profile['initial_speed_mps'])
        self.acceleration = float(profile['acceleration_mps2'])
        self.creeping_speed = float(profile.get('creeping_speed_mps', 0.0))
        self.creeping_boost = float(profile.get('creeping_correction_boost', 0.0))
        self.stationary_damping = float(profile.get('stationary_damping_weight', 0.0))
        self.lateral_damping_distance = profile.get('lateral_damping_distance_m')
        if self.lateral_damping_distance is not None:
            self.lateral_damping_distance = float(self.lateral_damping_distance)

    def forward(self, prediction, last, eligible, phase_age_steps, history=None, history_valid=None):
        if self.tail_fraction is not None:
            return self.expected_launch(prediction, last, eligible, phase_age_steps, history, history_valid)
        zones = last[..., 2].long()
        age = torch.full_like(zones, -1)
        remaining = torch.zeros_like(zones)
        direction = prediction.new_zeros(*zones.shape, 2)
        for light, approaches in self.groups.items():
            in_group = torch.zeros_like(eligible)
            for zone in approaches:
                on_zone = zones == zone
                in_group |= on_zone
                forward = prediction.new_tensor(self.geometry[zone][2:]).neg()
                direction = torch.where(on_zone[..., None], forward, direction)
            green = last[..., 4 + light] == 0
            group_age = phase_age_steps[:, light - 1].contiguous()
            delays = getattr(self, f'delays_{light}')
            first_remaining = torch.searchsorted(delays, group_age)
            n_remaining = delays.numel() - first_remaining
            rank = first_remaining + ((n_remaining - 1) * self.quantile).round().long()
            onset = delays[rank.clamp(0, delays.numel() - 1)]
            known = in_group & green & (group_age[:, None] >= 0) & (n_remaining[:, None] >= 3)
            age = torch.where(known, group_age[:, None], age)
            remaining = torch.where(known, (onset - group_age)[:, None], remaining)
        offsets = torch.arange(1, prediction.size(1) + 1, device=prediction.device)
        elapsed = (offsets.view(1, -1, 1) - remaining[:, None]).clamp_min(0) * self.dt
        expected = self.initial_speed * elapsed + 0.5 * self.acceleration * elapsed.square()
        longitudinal = ((prediction - last[:, None, :, :2]) * direction[:, None]).sum(dim=-1)
        correction = (expected - longitudinal).clamp_min(0)
        correction = torch.where((eligible & (age >= 0))[:, None], correction, 0.0)
        return prediction + self.weight * correction[..., None] * direction[:, None]

    def expected_launch(self, prediction, last, eligible, phase_age_steps, history, history_valid):
        """Average possible launch paths, allowing earlier reactions when forward creep is observed."""
        result = prediction.clone()
        zones = last[..., 2].long()
        offsets = torch.arange(1, prediction.size(1) + 1, device=prediction.device)
        for light, approaches in self.groups.items():
            ages = phase_age_steps[:, light - 1]
            for zone in approaches:
                selected = eligible & (zones == zone) & (last[..., 4 + light] == 0) & (ages[:, None] >= 0)
                batches, agents = torch.where(selected)
                if not agents.numel():
                    continue
                paths = prediction[batches, :, agents]
                anchor = last[batches, agents, :2]
                direction = prediction.new_tensor(self.geometry[zone][2:]).neg()
                creeping = torch.zeros_like(agents, dtype=torch.bool)
                clear_forward_motion = creeping
                if history is not None and history_valid is not None and history.size(1) >= 5:
                    positions = history[batches, -5:, agents, :2]
                    forward_speed = (positions.diff(dim=1) * direction).sum(dim=-1) / self.dt
                    fully_observed = history_valid[batches, -5:, agents].all(dim=1)
                    creeping = (fully_observed & (forward_speed > 0).all(dim=1)
                                & (forward_speed.mean(dim=1) > self.creeping_speed))
                    clear_forward_motion = (fully_observed
                                            & ((forward_speed > 0.035).sum(dim=1) >= 3)
                                            & (forward_speed[:, -2:].mean(dim=1) > 0.15))

                delays = getattr(self, f'delays_{light}')
                age = ages[batches]
                still_waiting = delays[None] >= age[:, None]
                counts = still_waiting.sum(dim=-1)
                # With no forward motion, use the slower part of the remaining reactions.
                skip = (counts * (self.tail_fraction * ~creeping)).floor().long()
                plausible = still_waiting & (still_waiting.cumsum(dim=-1) > skip[:, None])
                elapsed = (offsets[None, :, None] + age[:, None, None] - delays).clamp_min(0) * self.dt
                distance = self.initial_speed * elapsed + 0.5 * self.acceleration * elapsed.square()
                expected = (distance * plausible[:, None]).sum(dim=-1) / plausible.sum(dim=-1).clamp_min(1)[:, None]
                displacement = paths - anchor[:, None]
                longitudinal = (displacement * direction).sum(dim=-1)
                gap = expected - longitudinal
                correction = (self.weight + self.creeping_boost * creeping[:, None]) * gap.clamp_min(0)
                correction += self.stationary_damping * ~creeping[:, None] * gap.clamp_max(0)
                correction = correction.masked_fill(counts[:, None] < 3, 0.0)
                corrected = paths + correction[..., None] * direction
                if self.lateral_damping_distance is not None and self.inference_modules.get('green_lateral_damping', True):
                    lateral = displacement - longitudinal[..., None] * direction
                    stationary = (counts >= 3) & ~creeping & ~clear_forward_motion
                    damping = stationary[:, None] * torch.exp(-expected / self.lateral_damping_distance)
                    corrected = corrected - damping[..., None] * lateral
                result[batches, :, agents] = corrected
        return result


def shift_trajectories(prediction, anchor, shift):
    """Delay a path by whole forecast steps without changing its spatial geometry."""
    offsets = torch.arange(1, prediction.size(1) + 1, device=prediction.device).view(1, -1, 1)
    indices = (offsets - shift[:, None]).clamp_min(0)
    path = torch.cat((anchor[:, None], prediction), dim=1)
    return path.gather(1, indices[..., None].expand_as(prediction))


def delay_until_green(prediction, anchor, eligible, release_offset_frames, stride, distance_threshold):
    """Delay predicted sustained starts until the earliest estimated green step."""
    horizon = prediction.size(1)
    valid_steps = torch.ones_like(prediction[..., 0], dtype=torch.bool)
    start = sustained_start_step(anchor, prediction, valid_steps, distance_threshold)
    release = (release_offset_frames + stride - 1) // stride
    shift = (release - 1 - start).clamp(min=0, max=horizon)
    shift = torch.where(eligible & (release_offset_frames > 0) & (start < horizon), shift, 0)
    return shift_trajectories(prediction, anchor, shift)


def delay_following_trajectories(prediction, anchor, waiting, first_car, front_index,
                                 delay_steps, distance_threshold):
    """Retain the path geometry while delaying starts that precede their front car."""
    horizon = prediction.size(1)
    front = front_index.clamp_min(0)
    constrained = waiting & ~first_car & (front_index >= 0) & waiting.gather(1, front)
    valid_steps = torch.ones_like(prediction[..., 0], dtype=torch.bool)
    start = sustained_start_step(anchor, prediction, valid_steps, distance_threshold)
    ordered = start
    for _ in range(min(start.size(1) - 1, (horizon + delay_steps - 1) // delay_steps)):
        follow = (ordered.gather(1, front) + delay_steps).clamp_max(horizon)
        ordered = torch.where(constrained, torch.maximum(start, follow), start)
    shift = torch.where(ordered == horizon, horizon, ordered - start)
    shift = torch.where(ordered != start, shift, 0)
    return shift_trajectories(prediction, anchor, shift)


def startup_targets(scene, target_xy, input_valid, target_valid, config):
    """Return first sustained-motion step and a mask for fully observed starts."""
    waiting = waiting_queue_mask(scene, input_valid, config)
    history_steps = torch.arange(scene.size(1), device=scene.device)
    last_step = torch.where(input_valid, history_steps.view(1, -1, 1), -1).amax(dim=1)
    gather = last_step.clamp_min(0).view(scene.size(0), 1, scene.size(2), 1)
    anchor = scene[..., :2].gather(1, gather.expand(-1, -1, -1, 2)).squeeze(1)
    observed = torch.cat((input_valid.gather(1, last_step.clamp_min(0).unsqueeze(1)), target_valid), dim=1)
    pair_valid = observed[:, 1:] & observed[:, :-1]
    distance_threshold = (float(config['startup_move_speed_mps']) * int(config['dwn_smple'])
                          / float(config['frame_rate_hz']))
    event_step = sustained_start_step(anchor, target_xy, pair_valid, distance_threshold)
    horizon = target_xy.size(1)
    has_event = event_step < horizon
    prefix_observed = target_valid.to(torch.int32).cumprod(dim=1).bool()
    confirmation_index = (event_step + 1).clamp(max=target_valid.size(1) - 1)
    event_confirmed = has_event & prefix_observed.gather(
        1, confirmation_index.unsqueeze(1)).squeeze(1)

    complete = target_valid.all(dim=1)
    valid_label = waiting & (event_confirmed | complete)
    labels = torch.full(waiting.shape, horizon, dtype=torch.long, device=scene.device)
    labels = torch.where(event_confirmed, event_step, labels)
    return labels, valid_label


def startup_loss(logits, labels, valid, no_event_weight=0.1):
    if not valid.any():
        return logits.sum() * 0.0
    selected_labels = labels[valid]
    sample_weights = torch.where(
        selected_labels == logits.size(-1) - 1,
        logits.new_tensor(no_event_weight), logits.new_tensor(1.0))
    loss = torch.nn.functional.cross_entropy(logits[valid], selected_labels, reduction='none')
    return (loss * sample_weights).sum() / sample_weights.sum()


def startup_metrics(logits, labels, valid, frame_rate_hz, dwn_smple):
    if not valid.any():
        return {
            'count': 0, 'event_count': 0, 'time_mae_s': float('nan'),
            'event_precision': float('nan'), 'event_recall': float('nan'),
        }
    probabilities = logits[valid].softmax(dim=-1)
    truth = labels[valid]
    horizon = logits.size(-1) - 1
    event = truth < horizon
    predicted_event = probabilities[:, :horizon].sum(dim=-1) >= 0.5
    result = {
        'count': int(valid.sum()),
        'event_count': int(event.sum()),
        'event_precision': float(((predicted_event & event).sum() / predicted_event.sum().clamp_min(1)).item()),
        'event_recall': float(((predicted_event & event).sum() / event.sum().clamp_min(1)).item()),
        'no_start_false_alarm_rate': float(
            (predicted_event[~event]).float().mean().item()) if (~event).any() else float('nan'),
    }
    if event.any():
        predicted_step = probabilities[event, :horizon].argmax(dim=-1)
        result['time_mae_s'] = float(
            ((predicted_step - truth[event]).abs().float().mean()
             * dwn_smple / frame_rate_hz).item())
    else:
        result['time_mae_s'] = float('nan')
    return result
