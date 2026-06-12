import torch
import torch.nn as nn


import torch
import torch.nn as nn

class ContinusParalleConv(nn.Module):
    # 一个连续的卷积模块，包含BatchNorm 在前 和 在后 两种模式
    def __init__(self, in_channels, out_channels, pre_Batch_Norm = True):
        super(ContinusParalleConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        if pre_Batch_Norm:
          self.Conv_forward = nn.Sequential(
            nn.BatchNorm2d(self.in_channels),
            nn.ReLU(),
            nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1))

        else:
          self.Conv_forward = nn.Sequential(
            nn.Conv2d(self.in_channels, self.out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU())

    def forward(self, x):
        x = self.Conv_forward(x)
        return x
class UpBilinear(nn.Module):
    def __init__(self, in_ch, out_ch, norm_groups=16):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(norm_groups, out_ch), out_ch),
            # nn.BatchNorm2d(min(norm_groups, out_ch), out_ch),
            # nn.BatchNorm2d(out_ch),            
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(self.up(x))

# 轻量 MaxBlurPool（无第三方包）
class MaxBlurPool2d(nn.Module):
    def __init__(self, kernel_size=3, stride=2):
        super().__init__()
        # 固定 3x3 低通核
        k = torch.tensor([[1,2,1],[2,4,2],[1,2,1]], dtype=torch.float32)
        k = (k/k.sum()).view(1,1,3,3)
        self.register_buffer("k", k)
        self.pool = nn.MaxPool2d(2, stride=1)  # 先致密池化
        self.stride = stride
        self.pad = nn.ReplicationPad2d(1)
    def forward(self, x):
        x = self.pool(x)
        x = nn.functional.conv2d(self.pad(x), self.k.expand(x.size(1),1,3,3), 
                                 stride=self.stride, groups=x.size(1))
        return x


#         return self.conv(x)


# ======================
# 细长物体增强模块 LTOM
# ======================
class LongThinObjectModule(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv_h = nn.Conv2d(ch, ch, (1,7), padding=(0,3))
        self.conv_v = nn.Conv2d(ch, ch, (7,1), padding=(3,0))
        self.relu = nn.ReLU(inplace=True)
        self.bn = nn.BatchNorm2d(ch)

    def forward(self, x):
        out = self.conv_h(x) + self.conv_v(x)
        out = self.bn(out)
        return self.relu(out + x)  # residual


class ImprovedLCE(nn.Module):
    """
    改进的LCE模块，使用多尺度卷积核来增强不同尺度的局部连通性。
    """
    def __init__(self, ch, max_gain=0.1, scales=[1, 2, 3]):
        super().__init__()
        self.max_gain = max_gain

        # 多尺度卷积
        self.convs = nn.ModuleList()
        for s in scales:
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch, 3, padding=s, dilation=s, groups=ch, bias=False),
                    nn.BatchNorm2d(ch),
                    nn.ReLU(inplace=True)
                )
            )

        # 融合卷积
        self.fusion = nn.Sequential(
            nn.Conv2d(ch * len(scales), ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True)
        )

        # 可学习的gate，控制增强幅度
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, ch, 1, bias=True),
            nn.Sigmoid()
        )

        # 初始化gate为小值，默认不增强太多
        nn.init.constant_(self.gate[1].weight, 0.05)
        nn.init.constant_(self.gate[1].bias, 0.0)

    def forward(self, x):
        # 多尺度特征
        features = [conv(x) for conv in self.convs]
        concat = torch.cat(features, dim=1)
        fused = self.fusion(concat)

        # 通过gate控制增强幅度
        g = self.gate(x) * self.max_gain
        out = x + g * fused
        return out
class UnetPlusPlus(nn.Module):
    def __init__(self, num_classes, deep_supervision=False,pretrained=False,backbone=None):
        super(UnetPlusPlus, self).__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.pretrained = pretrained
        self.backbone = backbone

        self.filters = [64, 128, 256, 512, 1024]

        self.CONV3_1 = ContinusParalleConv(512*2, 512, pre_Batch_Norm = True)

        self.CONV2_2 = ContinusParalleConv(256*3, 256, pre_Batch_Norm = True)
        self.CONV2_1 = ContinusParalleConv(256*2, 256, pre_Batch_Norm = True)

        self.CONV1_1 = ContinusParalleConv(128*2, 128, pre_Batch_Norm = True)

        self.CONV1_2 = ContinusParalleConv(128*3, 128, pre_Batch_Norm = True)
        self.CONV1_3 = ContinusParalleConv(128*4, 128, pre_Batch_Norm = True)

        self.CONV0_1 = ContinusParalleConv(64*2, 64, pre_Batch_Norm = True)
        self.CONV0_2 = ContinusParalleConv(64*3, 64, pre_Batch_Norm = True)
        self.CONV0_3 = ContinusParalleConv(64*4, 64, pre_Batch_Norm = True)
        self.CONV0_4 = ContinusParalleConv(64*5, 64, pre_Batch_Norm = True)


        self.stage_0 = ContinusParalleConv(3, 64, pre_Batch_Norm = False)
        self.stage_1 = ContinusParalleConv(64, 128, pre_Batch_Norm = False)
        self.stage_2 = ContinusParalleConv(128, 256, pre_Batch_Norm = False)
        self.stage_3 = ContinusParalleConv(256, 512, pre_Batch_Norm = False)
        self.stage_4 = ContinusParalleConv(512, 1024, pre_Batch_Norm = False)

        # self.pool1 = MaxBlurPool2d()  # 接口保持一致
        self.pool2 = nn.MaxPool2d(2)
        # self.pool3 = EdgePreserveBlurPool2d(kernel_size=3, stride=2, edge_sensitivity=4.0)
        # self.pool = LearnableMaxBlurPool2d()


        self.upsample_3_1 = UpBilinear(1024, 512)

        self.upsample_2_1 = UpBilinear(512, 256) 
        self.upsample_2_2 = UpBilinear(512, 256) 

        self.upsample_1_1 = UpBilinear(256, 128) 
        self.upsample_1_2 = UpBilinear(256, 128)
        self.upsample_1_3 = UpBilinear(256, 128) 

        self.upsample_0_1 = UpBilinear(128, 64) 
        self.upsample_0_2 = UpBilinear(128, 64) 
        self.upsample_0_3 = UpBilinear(128, 64) 
        self.upsample_0_4 = UpBilinear(128, 64) 

        # ---------------- DEM + LTOM ----------------
        # self.dem0 = DetailEnhanceModule(64)
        # self.dem1 = DetailEnhanceModule(128)

        self.ltom0 = LongThinObjectModule(64)
        self.ltom1 = LongThinObjectModule(128)
        # self.thin_conn_0 = ThinCrackConnectivityModule(ch=64)
        # self.lce0 = LocalConnectivityEnhance(64)   # 对应 x0_1
        # self.lce1 = LocalConnectivityEnhance(128)  # 对应 x1_1
        
        self.lce0_0 = ImprovedLCE(64, max_gain=0.1)
            # 在x_0_4后加入LCE
        # self.lce0_4 = ImprovedLCE(64, max_gain=0.1)
 
        # 分割头
        self.final_super_0_1 = nn.Sequential(
          nn.BatchNorm2d(64),
          nn.ReLU(),
          nn.Conv2d(64, self.num_classes, 3, padding=1),
        )        
        self.final_super_0_2 = nn.Sequential(
          nn.BatchNorm2d(64),
          nn.ReLU(),
          nn.Conv2d(64, self.num_classes, 3, padding=1),
        )        
        self.final_super_0_3 = nn.Sequential(
          nn.BatchNorm2d(64),
          nn.ReLU(),
          nn.Conv2d(64, self.num_classes, 3, padding=1),
        )        
        self.final_super_0_4 = nn.Sequential(
          nn.BatchNorm2d(64),
          nn.ReLU(),
          nn.Conv2d(64, self.num_classes, 3, padding=1),
        )        

        
    def forward(self, x):
        x_0_0 = self.stage_0(x)#64
        # x_0_1 = self.lce0(x_0_0)
        # x_0_0 = self.thin_conn_0(x_0_0)
        x_0_0 = self.lce0_0(x_0_0)
        x_1_0 = self.stage_1(self.pool2(x_0_0))#128
        x_2_0 = self.stage_2(self.pool2(x_1_0))
        x_3_0 = self.stage_3(self.pool2(x_2_0))
        x_4_0 = self.stage_4(self.pool2(x_3_0))
        
        x_0_1 = torch.cat([self.upsample_0_1(x_1_0) , x_0_0], 1)
        x_0_1 =  self.CONV0_1(x_0_1)
        # x_0_1 = self.lce0(x_0_1)
        # x_0_1 = self.dem0(x_0_1)
        x_0_1 = self.ltom0(x_0_1)

        
        x_1_1 = torch.cat([self.upsample_1_1(x_2_0), x_1_0], 1)
        x_1_1 = self.CONV1_1(x_1_1) 
        # x_1_1 = self.dem1(x_1_1)
        x_1_1 = self.ltom1(x_1_1)
        # x_1_1 = self.lce1(x_1_1)
        x_2_1 = torch.cat([self.upsample_2_1(x_3_0), x_2_0], 1)
        x_2_1 = self.CONV2_1(x_2_1)
        
        x_3_1 = torch.cat([self.upsample_3_1(x_4_0), x_3_0], 1)
        x_3_1 = self.CONV3_1(x_3_1)
 
        x_2_2 = torch.cat([self.upsample_2_2(x_3_1), x_2_0, x_2_1], 1)
        x_2_2 = self.CONV2_2(x_2_2)
        
        x_1_2 = torch.cat([self.upsample_1_2(x_2_1), x_1_0, x_1_1], 1)
        x_1_2 = self.CONV1_2(x_1_2)
        
        x_1_3 = torch.cat([self.upsample_1_3(x_2_2), x_1_0, x_1_1, x_1_2], 1)
        x_1_3 = self.CONV1_3(x_1_3)
 
        x_0_2 = torch.cat([self.upsample_0_2(x_1_1), x_0_0, x_0_1], 1)
        x_0_2 = self.CONV0_2(x_0_2)
        
        x_0_3 = torch.cat([self.upsample_0_3(x_1_2), x_0_0, x_0_1, x_0_2], 1)
        x_0_3 = self.CONV0_3(x_0_3)
        
        x_0_4 = torch.cat([self.upsample_0_4(x_1_3), x_0_0, x_0_1, x_0_2, x_0_3], 1)
        x_0_4 = self.CONV0_4(x_0_4)
    
    
        if self.deep_supervision:
            out_put1 = self.final_super_0_1(x_0_1)
            out_put2 = self.final_super_0_2(x_0_2)
            out_put3 = self.final_super_0_3(x_0_3)
            out_put4 = self.final_super_0_4(x_0_4)
            return [out_put1, out_put2, out_put3, out_put4]
        else:
            return self.final_super_0_4(x_0_4)


if __name__ == "__main__":
    print("deep_supervision: False")
    deep_supervision = False
    device = torch.device('cpu')
    inputs = torch.randn((1, 3, 224, 224)).to(device)
    model = UnetPlusPlus(num_classes=3, deep_supervision=deep_supervision).to(device)
    outputs = model(inputs)
    print(outputs.shape)    
    
    print("deep_supervision: True")
    deep_supervision = True
    model = UnetPlusPlus(num_classes=3, deep_supervision=deep_supervision).to(device)
    outputs = model(inputs)
    for out in outputs:
      print(out.shape)


