import torch
import torch.nn as nn
from model.MCTTM.Ablation.CCBAM import CCBAM
from model.MCTTM.resnet import ResNet

class InitialStem(nn.Module):
    """
    Initial convolution, batch normalization, ReLU and max pooling as a separate stem module.
    """
    def __init__(self, in_channels=3, out_channels=64):
        super(InitialStem, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class dualbranch_ResNet(nn.Module):
    def __init__(self, block, layers, zero_init_residual=False):
        super(dualbranch_ResNet, self).__init__()
        self.b1_in_planes = 64
        self.b2_in_planes = 64
        # 封装初始 stem 模块
        self.stem1 = InitialStem(in_channels=3, out_channels=64)
        self.stem2 = InitialStem(in_channels=3, out_channels=64)

        # 分支1四个阶段，每个阶段由多个 block 组成
        self.b1_layer1 = self._make_layer(block, 64, layers[0], branch='b1')
        self.b1_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b1')
        self.b1_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b1')
        self.b1_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b1')

        # 分支2四个阶段，每个阶段由多个 block 组成
        self.b2_layer1 = self._make_layer(block, 64, layers[0], branch='b2')
        self.b2_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b2')
        self.b2_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b2')
        self.b2_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b2')

        # 全局平均池化和全连接分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        #self.fc = nn.Linear(512 * block.expansion, num_classes)

        self.fusion1 = CCBAM(gate_channels=64)
        self.fusion2 = CCBAM(gate_channels=64)
        self.fusion3 = CCBAM(gate_channels=128)
        self.fusion4 = CCBAM(gate_channels=256)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 可选：零初始化残差分支的最后一个 BN
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, branch='b1'):
        if branch == 'b1':
            in_planes = self.b1_in_planes
        else:
            in_planes = self.b2_in_planes

        downsample = None
        if stride != 1 or in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(in_planes, planes, stride, downsample))
        in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(in_planes, planes))

        # 更新对应分支的 in_planes
        if branch == 'b1':
            self.b1_in_planes = in_planes
        else:
            self.b2_in_planes = in_planes
        return nn.Sequential(*layers)
        
    
    def forward(self, x1, x2):
        B, T, C, H, W = x1.size()
        x1 = x1.view(B*T,C,H,W)
        x2 = x2.view(B*T,C,H,W)

        x1 = self.stem1(x1)
        x2 = self.stem2(x2)
        x1, x2 = self.fusion1(x1, x2)

        x1 = self.b1_layer1(x1)
        x2 = self.b2_layer1(x2)
        x1, x2 = self.fusion2(x1, x2)

        x1 = self.b1_layer2(x1)
        x2 = self.b2_layer2(x2)
        x1, x2 = self.fusion3(x1, x2)

        x1 = self.b1_layer3(x1)
        x2 = self.b2_layer3(x2)
        x1, x2 = self.fusion4(x1, x2)

        x1 = self.b1_layer4(x1)
        x2 = self.b2_layer4(x2)
        x1 = self.avgpool(x1)
        x2 = self.avgpool(x2)
        x1 = torch.flatten(x1,1)
        x2 = torch.flatten(x2,1)
        x1 = x1.view(B,T,-1)
        x2 = x2.view(B,T,-1)
        
        #x = self.fc(x)
        return x1, x2
    
class dualbranch_ResNet_nospatial(nn.Module):
    def __init__(self, block, layers, zero_init_residual=False):
        super(dualbranch_ResNet_nospatial, self).__init__()
        self.b1_in_planes = 64
        self.b2_in_planes = 64
        # 封装初始 stem 模块
        self.stem1 = InitialStem(in_channels=3, out_channels=64)
        self.stem2 = InitialStem(in_channels=3, out_channels=64)

        # 分支1四个阶段，每个阶段由多个 block 组成
        self.b1_layer1 = self._make_layer(block, 64, layers[0], branch='b1')
        self.b1_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b1')
        self.b1_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b1')
        self.b1_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b1')

        # 分支2四个阶段，每个阶段由多个 block 组成
        self.b2_layer1 = self._make_layer(block, 64, layers[0], branch='b2')
        self.b2_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b2')
        self.b2_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b2')
        self.b2_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b2')

        # 全局平均池化和全连接分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        #self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 可选：零初始化残差分支的最后一个 BN
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, branch='b1'):
        if branch == 'b1':
            in_planes = self.b1_in_planes
        else:
            in_planes = self.b2_in_planes

        downsample = None
        if stride != 1 or in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(in_planes, planes, stride, downsample))
        in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(in_planes, planes))

        # 更新对应分支的 in_planes
        if branch == 'b1':
            self.b1_in_planes = in_planes
        else:
            self.b2_in_planes = in_planes
        return nn.Sequential(*layers)
        
    
    def forward(self, x1, x2):
        B, T, C, H, W = x1.size()
        x1 = x1.view(B*T,C,H,W)
        x2 = x2.view(B*T,C,H,W)

        x1 = self.stem1(x1)
        x2 = self.stem2(x2)

        x1 = self.b1_layer1(x1)
        x2 = self.b2_layer1(x2)

        x1 = self.b1_layer2(x1)
        x2 = self.b2_layer2(x2)

        x1 = self.b1_layer3(x1)
        x2 = self.b2_layer3(x2)

        x1 = self.b1_layer4(x1)
        x2 = self.b2_layer4(x2)
        x1 = self.avgpool(x1)
        x2 = self.avgpool(x2)
        x1 = torch.flatten(x1,1)
        x2 = torch.flatten(x2,1)
        x1 = x1.view(B,T,-1)
        x2 = x2.view(B,T,-1)
        
        #x = self.fc(x)
        return x1, x2


class dualbranch_ResNet_classes(nn.Module):
    def __init__(self, block, layers, zero_init_residual=False, num_classes=1):
        super(dualbranch_ResNet_classes, self).__init__()
        self.b1_in_planes = 64
        self.b2_in_planes = 64
        # 封装初始 stem 模块
        self.stem1 = InitialStem(in_channels=3, out_channels=64)
        self.stem2 = InitialStem(in_channels=3, out_channels=64)

        # 分支1四个阶段，每个阶段由多个 block 组成
        self.b1_layer1 = self._make_layer(block, 64, layers[0], branch='b1')
        self.b1_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b1')
        self.b1_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b1')
        self.b1_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b1')

        # 分支2四个阶段，每个阶段由多个 block 组成
        self.b2_layer1 = self._make_layer(block, 64, layers[0], branch='b2')
        self.b2_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b2')
        self.b2_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b2')
        self.b2_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b2')

        # 全局平均池化和全连接分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024 * block.expansion, num_classes)

        self.fusion1 = CCBAM(gate_channels=64)
        self.fusion2 = CCBAM(gate_channels=64)
        self.fusion3 = CCBAM(gate_channels=128)
        self.fusion4 = CCBAM(gate_channels=256)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 可选：零初始化残差分支的最后一个 BN
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, branch='b1'):
        if branch == 'b1':
            in_planes = self.b1_in_planes
        else:
            in_planes = self.b2_in_planes

        downsample = None
        if stride != 1 or in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(in_planes, planes, stride, downsample))
        in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(in_planes, planes))

        # 更新对应分支的 in_planes
        if branch == 'b1':
            self.b1_in_planes = in_planes
        else:
            self.b2_in_planes = in_planes
        return nn.Sequential(*layers)
        
    
    def forward(self, x1, x2):
        B, T, C, H, W = x1.size()
        x1 = x1.view(B*T,C,H,W)
        x2 = x2.view(B*T,C,H,W)

        x1 = self.stem1(x1)
        x2 = self.stem2(x2)
        x1, x2 = self.fusion1(x1, x2)

        x1 = self.b1_layer1(x1)
        x2 = self.b2_layer1(x2)
        x1, x2 = self.fusion2(x1, x2)

        x1 = self.b1_layer2(x1)
        x2 = self.b2_layer2(x2)
        x1, x2 = self.fusion3(x1, x2)

        x1 = self.b1_layer3(x1)
        x2 = self.b2_layer3(x2)
        x1, x2 = self.fusion4(x1, x2)

        x1 = self.b1_layer4(x1)
        x2 = self.b2_layer4(x2)
        x1 = self.avgpool(x1)
        x2 = self.avgpool(x2)
        x1 = torch.flatten(x1,1)
        x2 = torch.flatten(x2,1)
        x1 = x1.view(B,T,-1)
        x2 = x2.view(B,T,-1)
        x1 = x1.mean(dim=1)
        x2 = x2.mean(dim=1)
        fusion = torch.cat([x1,x2],dim=1)
        out = self.fc(fusion)
        return out


class dualbranch_ResNet_nospatial_class(nn.Module):
    def __init__(self, block, layers, zero_init_residual=False, num_classes=1):
        super(dualbranch_ResNet_nospatial_class, self).__init__()
        self.b1_in_planes = 64
        self.b2_in_planes = 64
        # 封装初始 stem 模块
        self.stem1 = InitialStem(in_channels=3, out_channels=64)
        self.stem2 = InitialStem(in_channels=3, out_channels=64)

        # 分支1四个阶段，每个阶段由多个 block 组成
        self.b1_layer1 = self._make_layer(block, 64, layers[0], branch='b1')
        self.b1_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b1')
        self.b1_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b1')
        self.b1_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b1')

        # 分支2四个阶段，每个阶段由多个 block 组成
        self.b2_layer1 = self._make_layer(block, 64, layers[0], branch='b2')
        self.b2_layer2 = self._make_layer(block, 128, layers[1], stride=2, branch='b2')
        self.b2_layer3 = self._make_layer(block, 256, layers[2], stride=2, branch='b2')
        self.b2_layer4 = self._make_layer(block, 512, layers[3], stride=2, branch='b2')

        # 全局平均池化和全连接分类层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 可选：零初始化残差分支的最后一个 BN
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, branch='b1'):
        if branch == 'b1':
            in_planes = self.b1_in_planes
        else:
            in_planes = self.b2_in_planes

        downsample = None
        if stride != 1 or in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(in_planes, planes, stride, downsample))
        in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(in_planes, planes))

        # 更新对应分支的 in_planes
        if branch == 'b1':
            self.b1_in_planes = in_planes
        else:
            self.b2_in_planes = in_planes
        return nn.Sequential(*layers)
        
    
    def forward(self, x1, x2):
        B, T, C, H, W = x1.size()
        x1 = x1.view(B*T,C,H,W)
        x2 = x2.view(B*T,C,H,W)

        x1 = self.stem1(x1)
        x2 = self.stem2(x2)

        x1 = self.b1_layer1(x1)
        x2 = self.b2_layer1(x2)

        x1 = self.b1_layer2(x1)
        x2 = self.b2_layer2(x2)

        x1 = self.b1_layer3(x1)
        x2 = self.b2_layer3(x2)

        x1 = self.b1_layer4(x1)
        x2 = self.b2_layer4(x2)
        x1 = self.avgpool(x1)
        x2 = self.avgpool(x2)
        x1 = torch.flatten(x1,1)
        x2 = torch.flatten(x2,1)
        x1 = x1.view(B,T,-1)
        x2 = x2.view(B,T,-1)
        
        x1 = x1.mean(dim=1)
        x2 = x2.mean(dim=1)
        fusion = torch.cat([x1,x2],dim=1)
        out = self.fc(fusion)
        return out


class dual_resnet34V2(nn.Module):
    def __init__(self, num_classes=1):
        super(dual_resnet34V2,self).__init__()
        self.branch1 = ResNet(BasicBlock, [3, 4, 6, 3])
        self.branch2 = ResNet(BasicBlock, [3, 4, 6, 3])
        self.fc = self.fc = nn.Linear(1024 , num_classes)
    def forward(self,x1,x2):
        x1 = self.branch1(x1)
        x2 = self.branch2(x2)
        x1 = x1.mean(dim=1)
        x2 = x2.mean(dim=1)
        fusion = torch.cat([x1,x2],dim=1)
        out = self.fc(fusion)
        return out


def Dual_resnet34():
    return dualbranch_ResNet(BasicBlock, [3, 4, 6, 3])

def Dual_resnet34_nospatial():
    return dualbranch_ResNet_nospatial(BasicBlock, [3, 4, 6, 3])

def resnet34():
    return dualbranch_ResNet(BasicBlock, [3, 4, 6, 3])


def Dual_resnet34_nospatial_classes():
    return dualbranch_ResNet_nospatial_class(BasicBlock, [3, 4, 6, 3])

def Dual_resnet34_classes():
    return dualbranch_ResNet_classes(BasicBlock, [3, 4, 6, 3])


