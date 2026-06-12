import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F


def CE_Loss(inputs, target, cls_weights, num_classes=21):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    temp_target = target.view(-1)

    CE_loss  = nn.CrossEntropyLoss(weight=cls_weights, ignore_index=num_classes)(temp_inputs, temp_target)
    return CE_loss

def Focal_Loss(inputs, target, cls_weights, num_classes=21, alpha=0.5, gamma=2):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    temp_target = target.view(-1)

    logpt  = -nn.CrossEntropyLoss(weight=cls_weights, ignore_index=num_classes, reduction='none')(temp_inputs, temp_target)
    pt = torch.exp(logpt)
    if alpha is not None:
        logpt *= alpha
    loss = -((1 - pt) ** gamma) * logpt
    loss = loss.mean()
    return loss

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.morphology import skeletonize
import numpy as np

def Skeleton_Loss(inputs, target, cls_weights=None, num_classes=2, mode='focal', alpha=0.75, gamma=0.5):
    """
    Skeleton 辅助监督 Loss 函数
    - inputs: [N, C, H, W] 网络输出 logits
    - target: [N, H, W] mask 标签 (0=背景, 1=裂纹)
    - cls_weights: 类权重, 可为 None
    - num_classes: 类别数量 (2: 背景 + skeleton)
    - mode: 'ce' 或 'focal'
    - alpha, gamma: focal loss 参数
    """
    # 1️⃣ 动态生成 skeleton 标签
    batch_np = target.cpu().numpy()
    skeleton_np_batch = []
    for mask_np in batch_np:
        skel = skeletonize(mask_np.astype(np.uint8))
        skeleton_np_batch.append(skel.astype(np.int64))
    skeleton_target = torch.from_numpy(np.stack(skeleton_np_batch, axis=0)).to(target.device)

    # 2️⃣ 调整输入大小
    n, c, h, w = inputs.size()
    nt, ht, wt = skeleton_target.size()
    if h != ht or w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode='bilinear', align_corners=True)

    # 3️⃣ flatten
    temp_inputs = inputs.transpose(1,2).transpose(2,3).contiguous().view(-1, c)
    temp_target = skeleton_target.view(-1)

    # 4️⃣ 计算损失
    if mode == 'ce':
        loss = nn.CrossEntropyLoss(weight=cls_weights, ignore_index=num_classes)(temp_inputs, temp_target)
    elif mode == 'focal':
        logpt = -nn.CrossEntropyLoss(weight=cls_weights, ignore_index=num_classes, reduction='none')(temp_inputs, temp_target)
        pt = torch.exp(logpt)
        if alpha is not None:
            logpt = logpt * alpha
        loss = -((1 - pt) ** gamma) * logpt
        loss = loss.mean()
    else:
        raise ValueError("mode should be 'ce' or 'focal'")

    return loss






def Dice_loss(inputs, target, beta=1, smooth = 1e-5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
        
    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c),-1)
    temp_target = target.view(n, -1, ct)

    #--------------------------------------------#
    #   计算dice loss
    #--------------------------------------------#
    tp = torch.sum(temp_target[...,:-1] * temp_inputs, axis=[0,1])
    fp = torch.sum(temp_inputs                       , axis=[0,1]) - tp
    fn = torch.sum(temp_target[...,:-1]              , axis=[0,1]) - tp

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    dice_loss = 1 - torch.mean(score)
    return dice_loss


def one_hot_labels(target, num_classes, ignore_index=None):
    """
    target: (N,H,W) int64
    return: (N,C,H,W) float32 one-hot; 忽略像素置全零
    """
    n, h, w = target.size()
    out = torch.zeros(n, num_classes, h, w, device=target.device, dtype=torch.float32)
    if ignore_index is not None:
        valid_mask = (target != ignore_index)
        # 将ignore像素暂时置0，不影响scatter后我们再用mask恢复
        safe_target = target.clone()
        safe_target[~valid_mask] = 0
        out.scatter_(1, safe_target.unsqueeze(1), 1.0)
        out = out * valid_mask.unsqueeze(1).float()
    else:
        out.scatter_(1, target.unsqueeze(1), 1.0)
    return out

def compute_sdf_2d(one_hot_np):
    """
    one_hot_np: (C,H,W) numpy float32 in {0,1}
    return: (C,H,W) numpy float32 signed distance:
            outside positive, inside negative, boundary ~ 0
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt as edt

    C, H, W = one_hot_np.shape
    sdf = np.zeros_like(one_hot_np, dtype=np.float32)

    for c in range(C):
        posmask = one_hot_np[c].astype(np.bool_)
        if posmask.any():
            negmask = ~posmask
            # 距边界的欧式距离
            dist_out = edt(negmask)  # outside distances
            dist_in  = edt(posmask)  # inside distances
            # 正在外 / 负在内（边界附近接近0）
            sdf[c] = dist_out - dist_in
            # 可选：严格将边界置0（对于数值稳定有帮助）
            # 使用形态学梯度近似边界
            # 这里简单处理：把pos像素邻域有neg的点近似认为边界
            # （不强制需要，保留注释）
        else:
            sdf[c] = 0.0
    return sdf

def Boundary_Loss(inputs, target, cls_weights=None, num_classes=2, ignore_index=None, reduction='mean'):
    """
    Boundary loss (SDF版)
    inputs:  (N,C,H,W) logits
    target:  (N,H,W)   int64
    cls_weights: Tensor[C] 或 None
    ignore_index: int 或 None（若与你的代码一致，可传 num_classes）
    reduction: 'mean' | 'sum' | 'none'
    公式：L = mean_x sum_c ( P_c(x) * SDF_c(x) * w_c )
    训练时最小化该项，可与 Dice/Focal 等组合
    """
    n, c, h, w = inputs.size()
    assert c == num_classes, f"num_classes mismatch: inputs has {c}, but num_classes={num_classes}"

    # 对齐空间尺寸（与Focal_Loss一致）
    if target.size(-1) != w or target.size(-2) != h:
        target = F.interpolate(target.unsqueeze(1).float(), size=(h, w), mode='nearest').squeeze(1).long()

    # 预测概率
    probs = F.softmax(inputs, dim=1)  # (N,C,H,W)

    # one-hot GT（忽略像素为全0）
    gt_1h = one_hot_labels(target, num_classes, ignore_index=ignore_index)  # (N,C,H,W)

    # 计算每个样本的SDF（在 no_grad 下，用 cpu/numpy/scipy 以节省显存）
    with torch.no_grad():
        sdfs = []
        for i in range(n):
            sdf_np = compute_sdf_2d(gt_1h[i].detach().float().cpu().numpy())  # (C,H,W)
            sdfs.append(torch.from_numpy(sdf_np))
        sdf = torch.stack(sdfs, dim=0).to(inputs.device)  # (N,C,H,W)

    # 类别权重
    if cls_weights is not None:
        # cls_weights: shape (C,)
        w = cls_weights.view(1, -1, 1, 1).to(inputs.device)
        sdf = sdf * w
        # 也可以把w乘到probs上，二者等价（数值略有不同但无所谓）

    # 忽略像素mask
    if ignore_index is not None:
        valid = (target != ignore_index).float().unsqueeze(1)  # (N,1,H,W)
        # 将无效像素处的贡献抹掉
        per_px = (probs * sdf).sum(dim=1, keepdim=True) * valid  # (N,1,H,W)
        if reduction == 'mean':
            denom = valid.sum().clamp_min(1.0)
            loss = per_px.sum() / denom
        elif reduction == 'sum':
            loss = per_px.sum()
        else:
            loss = per_px.squeeze(1)  # (N,H,W)
    else:
        per_px = (probs * sdf).sum(dim=1)  # (N,H,W)
        if reduction == 'mean':
            loss = per_px.mean()
        elif reduction == 'sum':
            loss = per_px.sum()
        else:
            loss = per_px  # (N,H,W)

    # 注意：经典定义是最小化 ∑ P * SDF（outside为正、inside为负），
    # 该项在数值上可为负值；优化器会自动往更小方向走。
    # 若你希望显式为正，可取 loss = torch.mean(torch.relu(per_px)) 或取相反数。
    # loss = -loss
    return loss









def weights_init(net, init_type='normal', init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and classname.find('Conv') != -1:
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
        elif classname.find('BatchNorm2d') != -1:
            torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
            torch.nn.init.constant_(m.bias.data, 0.0)
    print('initialize network with %s type' % init_type)
    net.apply(init_func)

def get_lr_scheduler(lr_decay_type, lr, min_lr, total_iters, warmup_iters_ratio = 0.05, warmup_lr_ratio = 0.1, no_aug_iter_ratio = 0.05, step_num = 10):
    def yolox_warm_cos_lr(lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter, iters):
        if iters <= warmup_total_iters:
            # lr = (lr - warmup_lr_start) * iters / float(warmup_total_iters) + warmup_lr_start
            lr = (lr - warmup_lr_start) * pow(iters / float(warmup_total_iters), 2) + warmup_lr_start
        elif iters >= total_iters - no_aug_iter:
            lr = min_lr
        else:
            lr = min_lr + 0.5 * (lr - min_lr) * (
                1.0 + math.cos(math.pi* (iters - warmup_total_iters) / (total_iters - warmup_total_iters - no_aug_iter))
            )
        return lr

    def step_lr(lr, decay_rate, step_size, iters):
        if step_size < 1:
            raise ValueError("step_size must above 1.")
        n       = iters // step_size
        out_lr  = lr * decay_rate ** n
        return out_lr

    if lr_decay_type == "cos":
        warmup_total_iters  = min(max(warmup_iters_ratio * total_iters, 1), 3)
        warmup_lr_start     = max(warmup_lr_ratio * lr, 1e-6)
        no_aug_iter         = min(max(no_aug_iter_ratio * total_iters, 1), 15)
        func = partial(yolox_warm_cos_lr ,lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter)
    else:
        decay_rate  = (min_lr / lr) ** (1 / (step_num - 1))
        step_size   = total_iters / step_num
        func = partial(step_lr, lr, decay_rate, step_size)

    return func

def set_optimizer_lr(optimizer, lr_scheduler_func, epoch):
    lr = lr_scheduler_func(epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
