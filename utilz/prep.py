"""Prepare continuous meter trajectories and explicit occupancy masks."""
import torch


def prepare_history(Scene, input_valid):
    input_valid = input_valid.to(device=Scene.device, dtype=torch.bool)
    if input_valid.shape != Scene.shape[:3]:
        raise ValueError('input_valid must match the batch, history, and agent dimensions')

    # MultiheadAttention cannot consume an all-masked row; expose one zero pad step
    # for entirely empty slots while retaining the true occupancy mask separately.
    scene_mask = ~input_valid.permute(0, 2, 1).reshape(-1, Scene.size(1))
    empty_slots = ~input_valid.any(dim=1).reshape(-1)
    if empty_slots.any():
        scene_mask[empty_slots, 0] = False
    return scene_mask


def prep_model_input(Scene, Adj_Mat_Scene, Target, input_valid, target_valid, config):
    target_valid = target_valid.to(device=Scene.device, dtype=torch.bool)
    if Scene.size(1) != Target.size(1):
        raise ValueError('history and future must have the same sampled step count')
    if target_valid.shape != Target.shape[:3]:
        raise ValueError('target_valid must match the batch, future, and agent dimensions')
    scene_mask = prepare_history(Scene, input_valid)

    target_xy = Target[:, :, :, config['xy_indx']].float()
    return Scene.float(), scene_mask, Adj_Mat_Scene.float(), target_xy, target_valid
