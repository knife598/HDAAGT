"""Shared layout and trajectory selection for absolute-meter GMM outputs."""
import torch


def unpack_gmm(outputs):
    """Read [..., K logits, K*2 world means, K*2 world log standard deviations]."""
    if outputs.ndim != 4 or outputs.size(-1) < 5 or outputs.size(-1) % 5:
        raise ValueError('GMM outputs must have shape (batch, future, agents, 5*K)')
    components = outputs.size(-1) // 5
    logits = outputs[..., :components]
    means = outputs[..., components:3 * components].unflatten(-1, (components, 2))
    log_std = outputs[..., 3 * components:].unflatten(-1, (components, 2))
    return logits, means, log_std


def pack_gmm(logits, means, log_std):
    if means.shape != log_std.shape or means.shape[:-1] != logits.shape:
        raise ValueError('GMM weights, means and scales must describe the same components')
    return torch.cat((logits, means.flatten(-2), log_std.flatten(-2)), dim=-1)


def trajectory_probabilities(outputs):
    """Choose weights from predictions alone, consistently for the whole horizon."""
    logits, _, _ = unpack_gmm(outputs)
    return logits.mean(dim=1).softmax(dim=-1)


def point_prediction(outputs, mode='top1'):
    if outputs.size(-1) == 2:
        return outputs
    _, means, _ = unpack_gmm(outputs)
    probabilities = trajectory_probabilities(outputs)
    if mode == 'mixture':
        return (means * probabilities[:, None, :, :, None]).sum(dim=-2)
    if mode != 'top1':
        raise ValueError('decode_mode must be top1 or mixture for GMM predictions')
    selected = probabilities.argmax(dim=-1)
    indices = selected[:, None, :, None, None].expand(
        -1, means.size(1), -1, 1, 2)
    return means.gather(-2, indices).squeeze(-2)


def map_candidates(outputs, transform):
    """Apply a meter-space rule to each candidate while retaining weights and scales."""
    if outputs.size(-1) == 2:
        return transform(outputs)
    logits, means, log_std = unpack_gmm(outputs)
    corrected = torch.stack(
        [transform(means[..., component, :]) for component in range(means.size(-2))],
        dim=-2)
    return pack_gmm(logits, corrected, log_std)


def oracle_prediction(outputs, target, valid):
    """Pick one complete candidate per agent using future truth, for oracle metrics only."""
    _, means, _ = unpack_gmm(outputs)
    distances = torch.linalg.vector_norm(means - target.unsqueeze(-2), dim=-1)
    weights = valid.unsqueeze(-1).to(distances.dtype)
    error = (distances * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
    selected = error.argmin(dim=-1)
    indices = selected[:, None, :, None, None].expand(
        -1, means.size(1), -1, 1, 2)
    return means.gather(-2, indices).squeeze(-2)
