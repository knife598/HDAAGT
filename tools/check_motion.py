#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""tools/check_motion.py —— 维度 / 基线 / 钳位 / 掩码 / 拟合速度 的快速自检

用法:
    python tools/check_motion.py -c configs/sind2.yaml
"""
import argparse
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.motion import (MotionResidualHead, feature_dim, fit_velocity,
                           fit_acceleration, build_features)


def main():
    ap = argparse.ArgumentParser(description='motion self-test')
    ap.add_argument('-c', '--config', default='configs/sind2.yaml')
    a = ap.parse_args()
    with open(a.config, encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)
    cfg['NFeatures'] = len(cfg['Columns_to_keep'])
    cfg['device'] = torch.device('cpu')
    cfg['hidden_size'] = 32            # 单测用小模型

    n_pass = n_fail = 0

    def check(name, ok, detail=''):
        nonlocal n_pass, n_fail
        if ok:
            n_pass += 1
            print('  [OK]   %s%s' % (name, ('  ' + detail) if detail else ''))
        else:
            n_fail += 1
            print('  [FAIL] %s   %s' % (name, detail))

    SL = int(cfg['sl']) // int(cfg['dwn_smple'])
    T = int(cfg['future']) // int(cfg['dwn_smple'])
    C = int(cfg['NFeatures'])
    B, N = 2, 6
    print('=' * 72)
    print('运动包自检  SL=%d T=%d 特征维度=%d' % (SL, T, feature_dim(cfg)))
    print('=' * 72)

    # ---- 场景：x 匀速 +2 m/步，全部有效 ----
    t = torch.arange(SL, dtype=torch.float32).view(1, SL, 1)
    coords = torch.zeros(B, SL, N, 2)
    coords[..., 0] = 100.0 + 2.0 * t
    coords[..., 1] = -20.0
    valid = torch.ones(B, SL, N, dtype=torch.bool)
    scene = torch.zeros(B, SL, N, C)
    scene[..., 2] = 0.0   # Zone
    scene[..., 3] = 1.0   # Tr1
    scene[..., 4] = 0.0   # Tr2

    # [1] 特征维度
    feats, basis, anchor, vel = build_features(coords, valid, scene, cfg)
    check('feats 维度 == feature_dim(cfg)', feats.size(-1) == feature_dim(cfg),
          '实际=%d 公式=%d' % (feats.size(-1), feature_dim(cfg)))
    check('feats 形状 [B,N,C]', tuple(feats.shape) == (B, N, feature_dim(cfg)),
          str(tuple(feats.shape)))
    check('feats 无 nan/inf', bool(torch.isfinite(feats).all()))

    # [2] 速度拟合：直线 2 m/步
    check('short_v = 2.0 m/步', torch.allclose(vel[0, 0], torch.tensor([2.0, 0.0]), atol=1e-4),
          str(vel[0, 0].tolist()))

    cf = coords.clone()
    cf[..., 0] = 100.0 + 3.0 * t
    cf[..., 1] = -20.0
    v_hi = fit_velocity(cf, valid, torch.full((B, N), SL - 1), samples_per_second=10.0)
    check('超速（3 m/步 @10Hz = 30 m/s > 25）被拒绝', float(v_hi.abs().max()) < 1e-6,
          'max=%.4f' % float(v_hi.abs().max()))
    v_lo = fit_velocity(cf, valid, torch.full((B, N), SL - 1), samples_per_second=2.0)
    check('同 3 m/步 @2Hz（6 m/s）保留',
          torch.allclose(v_lo[0, 0], torch.tensor([3.0, 0.0]), atol=1e-4),
          str(v_lo[0, 0].tolist()))

    # [3] 零初始化 => pred == CV 基线
    model = MotionResidualHead(cfg)
    model.eval()
    with torch.no_grad():
        out = model(coords, valid, scene)
    check('pred 形状 [B,T,N,2]', tuple(out['pred'].shape) == (B, T, N, 2),
          str(tuple(out['pred'].shape)))
    check('末层零初始化 => pred == baseline',
          torch.allclose(out['pred'], out['baseline'], atol=1e-5),
          'max|pred-base|=%.3e' % float((out['pred'] - out['baseline']).abs().max()))
    check('残差全 0', float(out['local_residual'].abs().max()) < 1e-7)

    # [4] 基线公式 = anchor + t·v
    steps = torch.arange(1, T + 1, dtype=torch.float32).view(1, T, 1, 1)
    manual = anchor[:, None] + steps * vel[:, None]
    check('baseline = anchor + t*v（手算对拍）',
          torch.allclose(out['baseline'], manual, atol=1e-4),
          'max|diff|=%.3e' % float((out['baseline'] - manual).abs().max()))

    # [5] 无历史槽位输出 0
    coords2 = coords.clone()
    valid2 = valid.clone()
    valid2[:, :, 0] = False
    coords2[:, :, 0] = 0.0
    with torch.no_grad():
        out2 = model(coords2, valid2, scene)
    check('无历史槽位 pred = 0', float(out2['pred'][:, :, 0].abs().max()) < 1e-6,
          'max=%.3e' % float(out2['pred'][:, :, 0].abs().max()))

    # [6] 钳位
    coords3 = coords.clone()
    coords3[..., 0] = 9e6
    coords3[..., 1] = -9e6
    with torch.no_grad():
        out3 = model(coords3, valid, scene)
    lim = float(cfg.get('max_coord_m', 1e4))
    check('pred 被钳在 ±max_coord_m', float(out3['pred'].abs().max()) <= lim + 1e-3,
          'max|pred|=%.1f lim=%.0f' % (float(out3['pred'].abs().max()), lim))

    # [7] CA（匀加速）基线：二次轨迹拟合出 a = 0.02 m/步²（10fps → 2 m/s²）
    ca_cfg = dict(cfg)
    ca_cfg['motion_baseline'] = 'cv_ca_blend'
    ca_cfg['accel_fit_steps'] = 10
    ca_cfg['accel_decay_steps'] = 20
    cq = torch.zeros(B, SL, N, 2)
    cq[..., 0] = 100.0 + 1.0 * t + 0.5 * 0.02 * t * t
    cq[..., 1] = -20.0
    a_fit = fit_acceleration(cq, valid, torch.full((B, N), SL - 1),
                             samples_per_second=10.0)
    check('fit_acceleration 还原 a=0.02 m/步²',
          torch.allclose(a_fit[0, 0], torch.tensor([0.02, 0.0]), atol=1e-4),
          str(a_fit[0, 0].tolist()))
    model_ca = MotionResidualHead(ca_cfg)
    model_ca.eval()
    with torch.no_grad():
        out_ca = model_ca(coords, valid, scene)
    check('cv_ca_blend 输出形状 / accel / 权重',
          tuple(out_ca['pred'].shape) == (B, T, N, 2)
          and tuple(out_ca['accel'].shape) == (B, N, 2)
          and out_ca['baseline_weight'] is not None
          and float(out_ca['baseline_weight'].min()) > 0.0
          and float(out_ca['baseline_weight'].max()) < 1.0,
          'pred=%s accel=%s' % (tuple(out_ca['pred'].shape),
                                tuple(out_ca['accel'].shape)))
    check('cv_ca_blend 初始化残差=0 => pred == baseline',
          torch.allclose(out_ca['pred'], out_ca['baseline'], atol=1e-5),
          'max|diff|=%.3e' % float((out_ca['pred'] - out_ca['baseline']).abs().max()))

    print('=' * 72)
    print('PASS %d / FAIL %d' % (n_pass, n_fail))
    print('=' * 72)
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
