"""utilz/prep.py —— 训练与评估共用的输入预处理（重构版：无 SOS/EOS）

与改造前的关键区别
------------------
1) **不再补 SOS / EOS 两帧**
   旧做法：15 帧 → 前后各补一帧 → 17 帧进模型 → 算损失时再切回首尾。
   这个"补了又切"带来两个问题：
     · 输出时间维(17)与真值(15)不一致，compute_loss / 解码里反复对齐，极易错位；
     · 补的占位帧坐标是人为值，会被 valid_mask 判成真车，引入约 12% 假样本。
   重构后：输入 30 帧、输出 30 帧，**逐帧对齐**，与同学版一致。

2) **两份占用掩码分开用**
   input_valid  : [B, SL, N] 历史每帧该槽位是否有车  → 只用于注意力的 key_padding_mask
   target_valid : [B, T,  N] 未来每帧该槽位是否有车  → 只用于损失/指标的分母
   数据本身一个字节都不动（旧做法是把不达标的整行乘 0，等于销毁样本）。
"""
import torch


def prepare_history(Scene, input_valid):
    """由 input_valid 生成 MHA 的 key_padding_mask。

    input_valid : [B, SL, N] bool，True = 该帧该槽位有车
    返回 scene_mask : [B*N, SL] bool，True = 要屏蔽的位置

    注意：MultiheadAttention 不允许某一整行全被屏蔽（softmax 除零）。
    因此对"整段历史都空"的槽位，放开第 0 个时间步，保留一个可注意的位置。
    """
    input_valid = input_valid.to(device=Scene.device, dtype=torch.bool)
    if input_valid.shape != Scene.shape[:3]:
        raise ValueError('input_valid 形状 %s 与 Scene 前三维 %s 不一致'
                         % (tuple(input_valid.shape), tuple(Scene.shape[:3])))
    scene_mask = ~input_valid.permute(0, 2, 1).reshape(-1, Scene.size(1))
    empty_slots = ~input_valid.any(dim=1).reshape(-1)
    if bool(empty_slots.any()):
        scene_mask[empty_slots, 0] = False
    return scene_mask


def prep_model_input(Scene, Adj_Mat_Scene, Target, input_valid, target_valid, config):
    """返回 (Scene, scene_mask, Adj, target_xy, target_valid)。

    Scene / Target 与输入同长度（不补 SOS/EOS）。target_xy 只取 xy 两列，单位米。
    """
    if Scene.size(1) != Target.size(1):
        raise ValueError('历史与未来的采样步数必须相同：Scene SL=%d，Target T=%d'
                         % (Scene.size(1), Target.size(1)))
    target_valid = target_valid.to(device=Scene.device, dtype=torch.bool)
    if target_valid.shape != Target.shape[:3]:
        raise ValueError('target_valid 形状 %s 与 Target 前三维 %s 不一致'
                         % (tuple(target_valid.shape), tuple(Target.shape[:3])))
    scene_mask = prepare_history(Scene, input_valid)
    target_xy = Target[:, :, :, config['xy_indx']].float()
    return Scene.float(), scene_mask, Adj_Mat_Scene.float(), target_xy, target_valid
