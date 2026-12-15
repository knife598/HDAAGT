"""
utilz/layout.py —— 通道布局账本（谁占几号通道、input_size 是多少、连续分支读哪些）

改造前，"通道数"这件事散落在四处，改一处忘三处就会崩：
    main.py            input_size = NFeatures + 8 + 7        （手写常量）
    config.yaml        Linear_indx: [7..21]                  （手写列表）
    utilz/utils.py     ExtractFeatures 里 cat 了几段          （手写顺序）
    Slide_()           自己跟自己比一下通道数                 （事后自检）

改造后只有 features.REGISTRY 一个事实来源，本文件负责把它翻译成需要的东西：
    input_size   = NFeatures + Σ(启用组的通道数)
    Linear_indx  = [NFeatures, input_size)                   连续分支读全部派生通道
    Traffic_indx = config 里那一行（Zone + 4 路灯，共 5 个嵌入表）

米制第一版（派生特征全删，NFeatures=7）会碰到一个边界情况：
    NFeatures=7 = xy(2) + Traffic(5)  ⇒  Linear_indx 为空。
    而 Traffic_Encoding_Layer 里 Linear 分支的宽度是 `2*hidden − Σtrf_embedding_dim`，
    取 0 时 `nn.LayerNorm(0)` / `nn.Linear(0, d)` 会直接报错。
这里的处理：**在线性分支宽度为 0 时把 Zone 从嵌入表挪到线性分支** ——
Zone 只有 9 个取值，走 LayerNorm+MLP 与走嵌入表等价，且不改变任何语义；
这样 Linear_indx=[2]、Linear 宽度=48，Traffic_indx=[3,4,5,6]（4 张路灯表）。
调用方式：main.py 加载 config 之后立刻 resolve(config)，之后所有地方都读 config。
"""
from utilz.features import REGISTRY, enabled_groups, n_derived


class Layout(object):
    """一次实验的通道布局快照。"""

    def __init__(self, n_raw, groups, counts, xy_indx, traffic_indx):
        self.n_raw = n_raw              # 原始列数（Columns_to_keep 的长度）
        self.groups = groups            # 启用的特征组，按拼接顺序
        self.counts = counts            # 每组占几个通道
        self.n_derived = sum(counts.values())
        self.n_channels = n_raw + self.n_derived
        self.input_size = self.n_channels
        self.xy_indx = list(xy_indx)    # 坐标在原始列里的位置（基础数据里固定 [0,1]）
        self.traffic_indx = list(traffic_indx)
        self.linear_indx = list(range(n_raw, self.n_channels))

    # 每个通道在原始 7 列之后的位置：{组名: (起始, 结束)}
    def ranges(self):
        out, cur = {}, self.n_raw
        for g in self.groups:
            n = self.counts[g]
            out[g] = (cur, cur + n)
            cur += n
        return out

    def summary(self):
        parts = ["原始 %d" % self.n_raw]
        for g in self.groups:
            a, b = self.ranges()[g]
            parts.append("%s %d (%d~%d)" % (g, self.counts[g], a, b - 1))
        s = ("input_size=%d = " % self.input_size) + " + ".join(parts)
        if self.linear_indx:
            s += "；连续特征 Linear_indx=[%d..%d] 共 %d 个" % (
                self.linear_indx[0], self.linear_indx[-1], len(self.linear_indx))
        else:
            s += "；连续特征 Linear_indx=[]（空）"
        return s

    def __repr__(self):
        return "<Layout %s>" % self.summary()


def _resolve_traffic_and_linear(config, n_raw):
    """决定 Traffic_indx（嵌入表）与 Linear_indx（线性分支），并保证线性宽度 > 0。

    · 正常情况（有派生特征）：线性分支读全部派生通道，嵌入表读 Zone + 4 路灯；
    · 米制极简情况（无派生特征）：把 Zone 挪进线性分支，避免 nn.Linear(0, d)。

    注意：挪动 Zone 时，trf_embedding_dim / trf_embedding_dict_size 必须同步裁掉对应项，
    否则模型侧 Σtrf_embedding_dim（含已挪走的 48 维）与实际创建的 embedding 数量不符，
    拼出来的宽度就不是 2*hidden，reshape 会直接报 size 错误。
    """
    traffic = list(config['Traffic_indx'])
    t_dim = list(config.get('trf_embedding_dim', []))
    t_size = list(config.get('trf_embedding_dict_size', []))
    # config 显式写了 Linear_indx 就以它为准（非空列表时生效），
    # 这样可以主动指定"哪些原始通道走连续分支"，而不是只能靠下面的兜底逻辑。
    explicit = list(config.get('Linear_indx') or [])
    if explicit:
        return traffic, t_dim, t_size, explicit
    linear = list(range(n_raw, n_raw + n_derived(config)))
    if linear:
        return traffic, t_dim, t_size, linear
    hidden = int(config['hidden_size'])
    width = 2 * hidden - int(sum(t_dim))
    if traffic and width > 0:
        linear = [traffic[0]]           # 把第一个嵌入通道（Zone）交给线性分支
        traffic = traffic[1:]
        t_dim = t_dim[1:]               # 同步裁剪：被挪走的通道不再占用 embedding 宽度
        t_size = t_size[1:]
    elif width <= 0:
        raise ValueError(
            "连续分支宽度 = 2*hidden_size − Σtrf_embedding_dim = %d ≤ 0，"
            "Traffic_Encoding_Layer 无法构造。请让 trf_embedding_dim 之和小于 %d，"
            "或启用至少一组派生特征。" % (width, 2 * hidden))
    return traffic, t_dim, t_size, linear


def resolve(config, fix_config=True):
    """按 features.REGISTRY + config 开关算出布局；默认顺手把 config 里的
    input_size / Linear_indx / Num_linear_inputs 写成一致的值（避免手写漂移）。"""
    n_raw = int(config['NFeatures'])
    groups = enabled_groups(config)
    counts = dict((g, REGISTRY[g][1]) for g in groups)
    traffic, t_dim, t_size, linear = _resolve_traffic_and_linear(config, n_raw)
    lay = Layout(n_raw, groups, counts, config['xy_indx'], traffic)
    lay.linear_indx = list(linear)
    if fix_config:
        config['input_size'] = lay.input_size
        config['Linear_indx'] = lay.linear_indx
        config['Num_linear_inputs'] = len(lay.linear_indx)
        config['Traffic_indx'] = lay.traffic_indx
        config['trf_embedding_dim'] = t_dim
        config['trf_embedding_dict_size'] = t_size
    return lay


def validate(config, actual_channels):
    """自检：实际产出的通道数必须与账本一致（不一致时给出可读的报错）。"""
    lay = resolve(config, fix_config=False)
    if int(actual_channels) != lay.input_size:
        raise ValueError(
            "特征通道数不一致：实际产出 %d，账本 input_size=%d。\n"
            "  %s\n"
            "常见原因：① config 的 Columns_to_keep 与 NFeatures 不符；"
            "② ExtractFeatures 里手工 cat 了未注册的通道；"
            "③ 开了 use_xxx 但没在 features.REGISTRY 登记通道数。"
            % (actual_channels, lay.input_size, lay.summary()))
    return lay
