"""
utilz/prep.py —— 训练与评估共用的输入预处理

把 DataLoader 吐出的原始 batch 变成模型输入，四步：
    1) Scene 在时间维前后补 SOS / EOS 两帧
    2) 邻接矩阵同步补两帧（用全 1，表示"没人知道 SOS/EOS 帧的邻接关系"）
    3) 生成 key_padding_mask（空槽位 = True，注意力里屏蔽掉）
    4) Target 补 SOS / EOS，并且只保留 xy 两列

放在 utilz/ 而不是 train.py，是为了避免：
    train.py → test.py → train.py 的循环导入。
"""
import torch

from models.modules import attach_sos_eos, create_src_mask


def prep_model_input(Scene, Adj_Mat_Scene,Target, sos, eos, config): # 数据输入预处理
    # 在加 SOS/EOS 之前取“最后观测帧”，作为 Δ 位移的锚点（含数据增强噪声，保证一致性）
    last_obs = Scene[:, -1:, :, config['xy_indx']] if config.get('target_mode') == 'delta' else None
    Scene = attach_sos_eos(Scene, sos, eos) 
    # 1、给 Scene 加 SOS/EOS-在时间维（dim=1）前后各加一帧
    Adj_Mat = torch.cat((torch.ones_like(Adj_Mat_Scene[:,:1]), Adj_Mat_Scene, torch.ones_like(Adj_Mat_Scene[:,:1])), dim=1)
    # 2、给Adj_Mat邻接矩阵加帧

    Scene_mask = create_src_mask(Scene, config.get('empty_index', 1))
    # 3、创建 Scene_mask（空位掩码）
    target_xy = Target[:,:,:, config['xy_indx']]
    if last_obs is not None:
        target_xy = target_xy - last_obs   # 预测相对位移 Δ（米），而不是绝对坐标
    Target = attach_sos_eos(target_xy, sos[:, config['xy_indx']], eos[:,config['xy_indx']])
    # 4、给 Target 加 SOS/EOS（只取 xy）

    return Scene, Scene_mask, Adj_Mat, Target
