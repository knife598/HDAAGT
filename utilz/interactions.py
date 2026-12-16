"""Causal queue relations from the latest observed Changchun vehicle states."""
import torch


def latest_scene_state(scene, valid):
    batch, steps, agents, channels = scene.shape
    times = torch.arange(steps, device=scene.device)
    last_step = torch.where(valid, times.view(1, -1, 1), -1).amax(dim=1)
    gather = last_step.clamp_min(0).view(batch, 1, agents, 1).expand(-1, 1, -1, channels)
    last = scene.gather(1, gather).squeeze(1)
    has_history = last_step >= 0
    return torch.where(has_history[..., None], last, 0.0), last_step, has_history


def queue_relations(last, has_history, config, *, include_front=True):
    """Return proximity adjacency and one directed edge from each follower to its leader."""
    positions = last[..., :2].float()
    distance = torch.cdist(positions, positions)
    zones = last[..., 2].long()
    active = has_history & (zones != 100) & (zones != 200)
    pairs = active.unsqueeze(-1) & active.unsqueeze(-2)
    adjacency = torch.exp(-distance / float(config['adjacency_scale_m'])) * pairs
    if not include_front:
        return adjacency, torch.zeros_like(active)

    front_index = direct_front_indices(last, active, config)
    has_front = front_index >= 0
    front_edge = torch.nn.functional.one_hot(front_index.clamp_min(0), num_classes=last.size(1))
    adjacency = torch.maximum(adjacency, front_edge * has_front.unsqueeze(-1))
    return adjacency, has_front


def direct_front_indices(last, active, config):
    """Locate the nearest car ahead on the same approach and lane, or return -1."""
    if not config.get('queue_geometry'):
        return torch.full_like(active, -1, dtype=torch.long)

    positions = last[..., :2].float()
    zones = last[..., 2].long()
    lane_index = int(config['lane_feature_index'])
    lanes = last[..., lane_index].long()
    zone_count = int(config['trf_embedding_dict_size'][0])
    origin = positions.new_zeros(zone_count, 2)
    direction = positions.new_zeros(zone_count, 2)
    inbound_zone = torch.zeros(zone_count, dtype=torch.bool, device=positions.device)
    for zone, geometry in config['queue_geometry'].items():
        origin[zone] = positions.new_tensor(geometry[:2])
        direction[zone] = positions.new_tensor(geometry[2:])
        inbound_zone[zone] = True

    valid_zone = (zones >= 0) & (zones < zone_count)
    safe_zone = zones.clamp(0, zone_count - 1)
    known_approach = active & valid_zone & inbound_zone[safe_zone] & lanes.gt(0)
    progress = ((positions - origin[safe_zone]) * direction[safe_zone]).sum(dim=-1)

    same_lane = ((zones.unsqueeze(-1) == zones.unsqueeze(-2))
                 & (lanes.unsqueeze(-1) == lanes.unsqueeze(-2)))
    gap_to_front = progress.unsqueeze(-1) - progress.unsqueeze(-2)
    possible_front = (known_approach.unsqueeze(-1) & known_approach.unsqueeze(-2)
                      & same_lane & (gap_to_front > 0)
                      & (gap_to_front <= float(config['queue_edge_gap_m'])))
    has_front = possible_front.any(dim=-1)
    nearest_gap = gap_to_front.masked_fill(~possible_front, torch.inf)
    return torch.where(has_front, nearest_gap.argmin(dim=-1), -1)


def waiting_queue_mask(scene, valid, config):
    """Identify stopped, lane-labeled vehicles in a signal-controlled queue."""
    if 'signal_by_zone' not in config or not config.get('lane_feature'):
        return torch.zeros_like(valid[:, -1])

    last, last_step, has_history = latest_scene_state(scene, valid)
    zones = last[..., 2].long()
    lane_index = int(config['lane_feature_index'])
    first_car_index = int(config['first_car_index'])
    lanes = last[..., lane_index].long()
    first_car = last[..., first_car_index]

    approach = torch.zeros_like(has_history)
    light = torch.zeros_like(zones)
    for zone, light_id in config['signal_by_zone'].items():
        on_zone = zones == zone
        approach |= on_zone
        light = torch.where(on_zone, light_id, light)
    countdown = torch.where(light == 1, last[..., 5], last[..., 6])

    times = torch.arange(scene.size(1), device=scene.device)
    relative_time = (times.view(1, -1, 1) - last_step[:, None]).to(scene.dtype)
    motion = torch.where(valid[..., None], scene[..., :2] - last[:, None, :, :2], 0.0)
    recent = valid & (relative_time >= -2)
    mean_time = (relative_time * recent).sum(dim=1) / recent.sum(dim=1).clamp_min(1)
    centered_time = (relative_time - mean_time[:, None]) * recent
    covariance = (centered_time[..., None] * motion).sum(dim=1)
    variance = centered_time.square().sum(dim=1)
    velocity = covariance / torch.where(variance > 0, variance, 1.0)[..., None]
    speed_mps = velocity.norm(dim=-1) * float(config['frame_rate_hz']) / int(config['dwn_smple'])
    enough_history = (recent.sum(dim=1) >= 2) & (variance > 0)
    progress = torch.zeros_like(speed_mps)
    valid_zone = (zones >= 0) & (zones < int(config['trf_embedding_dict_size'][0]))
    safe_zone = zones.clamp(0, int(config['trf_embedding_dict_size'][0]) - 1)
    geometry = config.get('queue_geometry', {})
    if geometry:
        origins = scene.new_zeros(int(config['trf_embedding_dict_size'][0]), 2)
        directions = scene.new_zeros(int(config['trf_embedding_dict_size'][0]), 2)
        for zone, values in geometry.items():
            origins[zone] = scene.new_tensor(values[:2])
            directions[zone] = scene.new_tensor(values[2:])
        progress = ((last[..., :2] - origins[safe_zone]) * directions[safe_zone]).sum(dim=-1)
    else:
        valid_zone = torch.zeros_like(valid_zone)

    spatially_queued = (progress >= 0) & (
        progress <= float(config['queue_wait_distance_m']))
    has_front = direct_front_indices(last, has_history, config) >= 0
    is_known_queue_member = (first_car == 1) | has_front
    return (valid[:, -1] & has_history & enough_history & approach & valid_zone & spatially_queued
            & lanes.ge(1) & lanes.le(2) & (first_car >= 0) & is_known_queue_member
            & (countdown >= 0) & (speed_mps <= float(config['startup_stop_speed_mps'])))
