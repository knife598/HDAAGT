"""Continuous, meter-based feature construction for the HDAAGT input."""
import torch


def select_history_agents(valid_mask, stride, max_nodes):
    """Rank eligible history slots without consulting any future observations."""
    sampled_valid = valid_mask[stride - 1::stride]
    counts = sampled_valid.sum(dim=0)
    eligible = counts >= max(1, sampled_valid.size(0) // 2)
    candidates = torch.where(eligible)[0]
    order = torch.argsort(counts[candidates], descending=True, stable=True)
    return candidates[order[:max_nodes]]


def distance_adjacency(scene, valid, config):
    """Build proximity weights from the same observed coordinates as the model."""
    scale_m = float(config['adjacency_scale_m'])
    if scale_m <= 0:
        raise ValueError('adjacency_scale_m must be positive')
    xy = scene[..., config['xy_indx']].float()
    distance_m = torch.cdist(xy, xy)
    active = valid & (scene[..., 2] != 100) & (scene[..., 2] != 200)
    pairs = active.unsqueeze(-1) & active.unsqueeze(-2)
    return torch.exp(-distance_m / scale_m) * pairs.to(distance_m.dtype)


def _common(fs, valid_mask, cfg):
    i0, i1 = cfg['xy_indx']
    x = fs[:, :, i0:i0 + 1]
    y = fs[:, :, i1:i1 + 1]
    valid = valid_mask.to(dtype=torch.bool)
    if valid.dim() == 3:
        valid = valid.squeeze(-1)
    if valid.shape != fs.shape[:2]:
        raise ValueError('valid_mask must have shape (T, N) or (T, N, 1)')

    # Backward differences keep every derived history feature causal.
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(y)
    if fs.size(0) > 1:
        pair_valid = (valid[1:] & valid[:-1]).unsqueeze(-1)
        dx[1:] = (x[1:] - x[:-1]) * pair_valid
        dy[1:] = (y[1:] - y[:-1]) * pair_valid

    fps = float(cfg['frame_rate_hz'])
    if fps <= 0:
        raise ValueError("config['frame_rate_hz'] must be positive")
    dt = 1.0 / fps
    vx = dx / dt
    vy = dy / dt

    origin = cfg['coordinate_origin_m']
    scale = float(cfg['coordinate_scale_m'])
    if scale <= 0:
        raise ValueError("config['coordinate_scale_m'] must be positive")
    flg = valid.unsqueeze(-1).to(fs.dtype)
    xc = ((x - float(origin[0])) / scale) * flg
    yc = ((y - float(origin[1])) / scale) * flg
    return dict(fs=fs, x=x, y=y, dx=dx, dy=dy, vx=vx, vy=vy,
                valid=valid, flg=flg, dt=dt, xc=xc, yc=yc)


def build_base(c, cfg):
    xc, yc, flg = c['xc'], c['yc'], c['flg']
    radius = torch.sqrt(xc ** 2 + yc ** 2) * flg
    bearing = torch.atan2(xc, yc) * flg
    return torch.cat((c['dx'], c['dy'], bearing, xc, yc, radius,
                      xc ** 2, yc ** 2), dim=2)


def build_kinematics(c, cfg):
    dx, dy, vx, vy, valid, flg = (
        c['dx'], c['dy'], c['vx'], c['vy'], c['valid'], c['flg'])
    ax = torch.zeros_like(vx)
    ay = torch.zeros_like(vy)
    if vx.size(0) > 2:
        triple_valid = (valid[2:] & valid[1:-1] & valid[:-2]).unsqueeze(-1)
        ax[2:] = ((vx[2:] - vx[1:-1]) / c['dt']) * triple_valid
        ay[2:] = ((vy[2:] - vy[1:-1]) / c['dt']) * triple_valid

    k3 = 3
    vx3 = torch.zeros_like(vx)
    vy3 = torch.zeros_like(vy)
    ok3 = torch.zeros_like(valid)
    if k3 < vx.size(0):
        ok3[k3:] = (valid[k3:] & valid[k3 - 1:-1]
                    & valid[k3 - 2:-2] & valid[:-k3])
        vx3[k3:] = ((c['x'][k3:] - c['x'][:-k3])
                    / (k3 * c['dt'])) * ok3[k3:].unsqueeze(-1)
        vy3[k3:] = ((c['y'][k3:] - c['y'][:-k3])
                    / (k3 * c['dt'])) * ok3[k3:].unsqueeze(-1)

    px = torch.zeros_like(dx)
    py = torch.zeros_like(dy)
    if k3 < dx.size(0):
        px[k3:] = dx[:-k3]
        py[k3:] = dy[:-k3]
    comparable = torch.zeros_like(valid)
    if k3 + 1 < dx.size(0):
        comparable[k3 + 1:] = (valid[k3 + 1:] & valid[k3:-1]
                              & valid[1:-k3] & valid[:-k3 - 1])
    comparison_mask = comparable.unsqueeze(-1).to(dx.dtype)
    cross = dx * py - dy * px
    dot = dx * px + dy * py
    nrm = torch.sqrt(cross ** 2 + dot ** 2) + 1e-6
    turn_sin = cross / nrm * comparison_mask
    turn_cos = dot / nrm * comparison_mask

    speed_now = torch.sqrt(dx ** 2 + dy ** 2)
    speed_past = torch.sqrt(px ** 2 + py ** 2)
    dspeed = ((speed_now - speed_past)
              / (speed_now + speed_past + 1e-6)) * comparison_mask
    return torch.cat((ax, ay, vx3, vy3, turn_sin, turn_cos, dspeed), dim=2)


def build_road_state(c, cfg):
    fs, flg, valid = c['fs'], c['flg'], c['valid']
    t, n = fs.shape[:2]
    nz = int(cfg.get('NZones', 10))
    device, dtype = fs.device, fs.dtype

    occ2 = valid.to(dtype)
    zone = fs[:, :, 2].long().clamp(0, nz - 1)
    occ = occ2.unsqueeze(-1)
    position = torch.cat((c['x'], c['y']), dim=2)
    speed_valid = torch.zeros_like(valid)
    speed_valid[1:] = valid[1:] & valid[:-1]
    speed = torch.sqrt(c['vx'] ** 2 + c['vy'] ** 2).squeeze(-1)
    speed = speed * speed_valid.to(dtype)
    stop = ((speed < float(cfg.get('stop_speed_mps', 0.5))) & speed_valid).to(dtype)

    def zone_scatter(src):
        result = torch.zeros(t, nz, dtype=dtype, device=device)
        result.scatter_add_(1, zone, src)
        return result

    count = zone_scatter(occ2)
    stopped = zone_scatter(stop)
    speed_sum = zone_scatter(speed)
    speed_count = zone_scatter(speed_valid.to(dtype))
    count_slot = torch.gather(count, 1, zone).unsqueeze(-1)
    stop_slot = torch.gather(stopped, 1, zone).unsqueeze(-1)
    speed_slot = torch.gather(speed_sum, 1, zone).unsqueeze(-1)
    speed_count_slot = torch.gather(speed_count, 1, zone).unsqueeze(-1)
    zone_count = count_slot / float(cfg.get('zone_count_scale', 10.0)) * occ
    zone_stop = stop_slot / float(cfg.get('zone_count_scale', 10.0)) * occ
    zone_speed = (speed_slot / speed_count_slot.clamp(min=1.0)
                  / float(cfg.get('zone_speed_scale_mps', 5.0))) * occ

    distances = torch.cdist(position, position)
    near = (distances <= float(cfg.get('near_radius_m', 20.0)))
    near &= valid.unsqueeze(-1) & valid.unsqueeze(-2)
    near_count = (near.sum(-1).to(dtype) - occ2).clamp(min=0.0).unsqueeze(-1)
    near_count = near_count / float(cfg.get('near_count_scale', 10.0)) * occ

    frame = torch.arange(t, dtype=dtype, device=device).view(t, 1)
    last_empty = torch.where(~valid, frame.expand(t, n), -torch.ones(t, n, dtype=dtype, device=device))
    last_empty = torch.cummax(last_empty, dim=0)[0]
    age_s = torch.where(valid, frame.expand(t, n) - last_empty,
                        torch.zeros(t, n, dtype=dtype, device=device)) * c['dt']
    age = (age_s / float(cfg.get('age_scale_s', 3.0))).unsqueeze(-1) * occ

    previous = torch.cat((torch.zeros(1, n, dtype=dtype, device=device), occ2[:-1]), dim=0)
    is_new = (occ2 * (1.0 - previous)).unsqueeze(-1)
    fraction = (torch.arange(t, dtype=dtype, device=device).view(t, 1)
                / max(t - 1, 1)).expand(t, n).unsqueeze(-1) * occ
    return torch.cat((occ, zone_count, zone_stop, zone_speed, near_count,
                      age, is_new, fraction), dim=2)


REGISTRY = {
    'base': (build_base, 8),
    'kinematics': (build_kinematics, 7),
    'road_state': (build_road_state, 8),
}

DEFAULT_ON = {
    'base': True,
    'kinematics': True,
    'road_state': False,
}


def is_enabled(name, cfg):
    if name == 'base':
        return True
    return bool(cfg.get('use_' + name, DEFAULT_ON.get(name, False)))


def enabled_groups(cfg):
    return [name for name in REGISTRY if is_enabled(name, cfg)]


def n_derived(cfg):
    return sum(REGISTRY[name][1] for name in enabled_groups(cfg))


def build_features(fs, cfg, valid_mask):
    """Return raw continuous meter inputs and enabled derived channels."""
    c = _common(fs, valid_mask, cfg)
    valid = c['valid'].unsqueeze(-1)
    out = [fs * valid.to(fs.dtype)]
    for name, (fn, expected) in REGISTRY.items():
        if not is_enabled(name, cfg):
            continue
        channels = fn(c, cfg)
        if channels.size(-1) != expected:
            raise RuntimeError(
                "feature group '%s' declares %d channels but produced %d"
                % (name, expected, channels.size(-1)))
        out.append(channels)
    return torch.cat(out, dim=2)
