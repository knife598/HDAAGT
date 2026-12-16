"""Apply Changchun's allowed lane routes to moving-vehicle forecasts."""
import json

import torch


def project_onto_routes(points, routes, last_point):
    starts = routes[:, :, :-1]
    segments = routes[:, :, 1:] - starts
    relative = points[:, None, :, None] - starts[:, :, None]
    segment_sq = segments.square().sum(-1).clamp_min(torch.finfo(routes.dtype).tiny)
    fractions = ((relative * segments[:, :, None]).sum(-1) / segment_sq[:, :, None]).clamp(0, 1)
    distance_sq = (relative - fractions[..., None] * segments[:, :, None]).square().sum(-1)
    segment_ids = torch.arange(starts.size(2), device=routes.device)
    distance_sq = distance_sq.masked_fill(segment_ids >= last_point[:, :, None, None], torch.inf)
    index = distance_sq.argmin(-1)
    fraction = fractions.gather(-1, index[..., None]).squeeze(-1)
    point_index = index[..., None].expand(-1, -1, -1, 2)
    nearest = starts.gather(2, point_index) + segments.gather(2, point_index) * fraction[..., None]
    error = distance_sq.gather(-1, index[..., None]).squeeze(-1).sqrt()
    return index + fraction, nearest, error


def align_to_routes(routes, last_point, history, prediction, travel):
    position, nearest, error = project_onto_routes(history, routes, last_point)
    along = position[..., -1:] + travel[:, None]
    limit = last_point[..., None]
    query = torch.minimum(along, limit)
    lower = torch.minimum(query.long(), limit - 1)
    index = lower[..., None].expand(-1, -1, -1, 2)
    path = torch.lerp(routes.gather(2, index), routes.gather(2, index + 1), (query - lower)[..., None])
    anchor_offset = history[:, None, -1] - nearest[:, :, -1]
    path += anchor_offset[:, :, None] * torch.exp(-travel[:, None, :, None] / 7)
    # Fade the correction in from the anchor and out at the end of the reference.
    coverage = ((limit - along) / 5).clamp(0, 1)
    difference = path - prediction[:, None]
    correction = difference * (coverage * (travel[:, None] / 4).clamp_max(1))[..., None]
    prediction_error = (difference.norm(dim=-1) * coverage).sum(-1) / coverage.sum(-1).clamp_min(1)
    return correction, error.mean(-1), prediction_error


class LaneRouteCorrection(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        settings = config['lane_routes']
        self.weight = float(settings['weight'])
        self.lane_index = config['lane_feature_index']
        self.samples_per_second = config['frame_rate_hz'] / config['dwn_smple']
        with open(settings['path'], encoding='utf-8') as stream:
            routes = json.load(stream)
        if not isinstance(routes, dict) or set(routes) != {str(zone) for zone in config['queue_geometry']}:
            raise ValueError('lane route data must cover the configured approaches')
        groups, route_points = [], []
        for zone, geometry in config['queue_geometry'].items():
            lanes = routes[str(zone)]
            if not isinstance(lanes, dict) or set(lanes) != {'1', '2'}:
                raise ValueError(f'zone {zone} requires routes for lanes 1 and 2')
            for lane, turn in ((1, 'left'), (2, 'right')):
                options = lanes[str(lane)]
                if not isinstance(options, dict) or set(options) != {'straight', turn}:
                    raise ValueError(f'zone {zone} lane {lane} requires straight and {turn} paths')
                for direction in ('straight', turn):
                    points = torch.tensor(options[direction], dtype=torch.float32)
                    if (points.ndim != 2 or points.size(1) != 2 or len(points) < 2
                            or not torch.isfinite(points).all()
                            or points.diff(dim=0).square().sum(-1).eq(0).any()):
                        raise ValueError(f'zone {zone} lane {lane} {direction} path must have distinct finite meter points')
                    route_points.append(points)
                groups.append((zone, lane, geometry))
        longest = max(map(len, route_points))
        padded = [torch.cat((points, points[-1:].expand(longest - len(points), -1))) for points in route_points]
        self.register_buffer('routes', torch.stack(padded).reshape(len(groups), 2, longest, 2))
        self.register_buffer('last_point', torch.tensor([len(points) - 1 for points in route_points]).reshape(-1, 2))
        self.register_buffer('zones', torch.tensor([zone for zone, _, _ in groups]))
        self.register_buffer('lanes', torch.tensor([lane for _, lane, _ in groups]))
        self.register_buffer('geometry', torch.tensor([geometry for _, _, geometry in groups], dtype=torch.float32))

    def forward(self, prediction, scene, valid, waiting):
        if scene.size(1) < 9:
            return prediction
        zones, lanes = scene[..., 2, None], scene[..., self.lane_index, None]
        eligible = valid[:, -9:].all(dim=1) & ~waiting
        anchors = scene[:, -1, :, :2]
        speed = (anchors - scene[:, -5, :, :2]).norm(dim=-1) * (self.samples_per_second / 4)
        eligible &= speed > 1.0
        same_zone = zones == self.zones
        same_lane = lanes == self.lanes
        observed = valid[..., None] & same_zone & same_lane
        opposing = valid[..., None] & same_zone & (lanes == 3 - self.lanes)
        stable = observed.unfold(1, 5, 1).all(dim=-1).any(dim=1)
        inside = (zones[:, -1] == 1) & ~opposing.any(dim=1)
        identified = stable & ~opposing[:, -8:].any(dim=1) & (observed[:, -1] | inside)
        eligible &= identified.sum(dim=-1) == 1

        progress = ((anchors[:, :, None] - self.geometry[:, :2]) * -self.geometry[:, 2:]).sum(-1)
        select = eligible[..., None] & identified & (progress >= -15) & (progress < 30)
        batches, agents, group = torch.where(select)
        if not batches.numel():
            return prediction
        history = scene[batches, -9:, agents, :2]
        paths = prediction[batches, :, agents]
        travel = torch.cat((history[:, -1:], paths), dim=1).diff(dim=1).norm(dim=-1).cumsum(1)
        correction, historical_error, path_error = align_to_routes(
            self.routes[group], self.last_point[group], history, paths, travel)
        scores = historical_error + path_error
        chosen = scores.argmin(dim=-1)
        rows = torch.arange(len(chosen), device=chosen.device)
        certain = (scores.diff(dim=-1)[:, 0].abs() >= 1.0) & (historical_error[rows, chosen] < 1.4)
        certain &= path_error[rows, chosen] >= 0.25
        result = prediction.clone()
        result[batches, :, agents] += correction[rows, chosen] * (self.weight * certain[:, None, None])
        return result
