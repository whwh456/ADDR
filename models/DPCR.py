import torch
import torch.nn as nn
import numpy as np
from scipy.spatial import cKDTree
import torch.nn.functional as F


import torch
import torch.nn as nn
import torch.nn.functional as F
# from . import pytorch_utils as pt_utils

import numpy as np
from sklearn.metrics import confusion_matrix


class DPCR(nn.Module):

    def __init__(self, num_coarse):
        super(DPCR,self).__init__()

        self.num_coarse = num_coarse
        self.latent_dim = 1024

        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 3, 1),
            nn.BatchNorm1d(3),
            nn.ReLU(inplace=True)
        )

        self.num_layers = 3
        self.d_out = [8, 32, 128]

        self.dilated_res_blocks = nn.ModuleList()  
        d_in = 3
        for i in range(self.num_layers):
            d_out = self.d_out[i]
            self.dilated_res_blocks.append(Dilated_res_block(d_in, d_out))
            d_in = 2 * d_out  
        d_out = d_in #256

        self.att_pooling_1 = Att_pooling_2(d_out,d_out) #[B,d_out,1]  [B,256,1]
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True)
        )
        self.Drb = Dilated_res_block(512, 512)
        self.att_pooling_2 = Att_pooling_2(1024, 1024)  # [B,d_out,1]

        self.mlp = nn.Sequential(
            nn.Linear(self.latent_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 3 * self.num_coarse)
        )

    def forward(self, xyz):
        B, N, _  = xyz.shape
        features = self.first_conv(xyz.transpose(1,2))
        features = features.unsqueeze(dim=3)  # Batch*channel*npoints*1 

        neighbour_idx = self.get_neigh_index(xyz)
        neigh_idx= neighbour_idx.to("cuda:0")
        # ###########################Encoder############################
        f_encoder_list = []  
        for i in range(self.num_layers):
            f_encoder_i = self.dilated_res_blocks[i](features, xyz, neigh_idx)  
            features = f_encoder_i
            f_encoder_list.append(f_encoder_i)
        # ###########################Encoder############################

        features = f_encoder_list[-1]  # [B,2d_out,npoints,1][B,256,n,1]
        feature = features.squeeze(-1)  # [B,2d_out,n)  [B,256,n]
        feature_global = self.att_pooling_1(feature)  # [B,2d_out,1)  [B,256,1]
        feature_agg = torch.cat([feature_global.expand(-1, -1, N), feature], dim=1)  # (B, 512, N)
        feature_agg = self.second_conv(feature_agg)
        feature_agg = feature_agg.unsqueeze(dim=3)

        features = self.Drb(feature_agg, xyz, neigh_idx)  # (B,1024,N,1)
        feature = features.squeeze(-1)  # [B,1024,N)
        feature_global = self.att_pooling_2(feature).squeeze(-1)  # (B,  1024, 1) -> (B,1024)
        # decoder
        coarse = self.mlp(feature_global).reshape(-1, self.num_coarse, 3)
        return coarse.contiguous()

    def get_neigh_index(self,point):
        points = point.detach().cpu()
        Bath_size = points.shape[0]
        neigh_idxs = []
        for i in range(Bath_size):  # 遍历每个点云
            kdtree = cKDTree(points[i])
            k = 16  # 指定每个点的相邻点个数为16
            distances, neigh_idx = kdtree.query(points[i], k=k + 1)
            neigh_idx = neigh_idx[:, 1:]  # 排除自身
            neigh_idxs.append(neigh_idx)
        neigh_idxs = np.array(neigh_idxs)
        return torch.tensor(neigh_idxs)


class Dilated_res_block(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()

        self.mlp1 = nn.Sequential(
            nn.Conv2d(d_in, d_out // 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(d_out//2),
        )
        self.lfa = Building_block(d_out)
        self.mlp2 = nn.Sequential(
            nn.Conv2d(d_out, d_out*2, kernel_size=(1, 1)),
            nn.BatchNorm2d(d_out*2),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(d_in, d_out * 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(d_out * 2),
        )

    def forward(self, feature, xyz, neigh_idx):
        f_pc = self.mlp1(feature)       
        f_pc = self.lfa(xyz, f_pc, neigh_idx)  
        f_pc = self.mlp2(f_pc) 
        shortcut = self.shortcut(feature)  
        return F.leaky_relu(f_pc + shortcut, negative_slope=0.2) 


class Building_block(nn.Module):
    def __init__(self, d_out):  # d_in = d_out//2
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv2d(10, d_out // 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(d_out // 2),
        )
        self.att_pooling_1 = Att_pooling(d_out, d_out // 2)

        self.mlp2 = nn.Sequential(
            nn.Conv2d(d_out // 2, d_out // 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(d_out // 2),
        )
        self.att_pooling_2 = Att_pooling(d_out, d_out)

    def forward(self, xyz, feature, neigh_idx):  # feature: Batch*channel*npoints*1
        f_xyz = self.relative_pos_encoding(xyz, neigh_idx)  # batch*npoint*nsamples*10  # 这里10个feature是固定的
        f_xyz = f_xyz.permute((0, 3, 1, 2))  # batch*10*npoint*nsamples  # 交换张量的维度
        f_xyz = self.mlp1(f_xyz)  # 将空间特征进行编码,对应图中position encoding
        f_neighbours = self.gather_neighbour(feature.squeeze(-1).permute((0, 2, 1)),
                                             neigh_idx)  # batch*npoint*nsamples*channel 得到K个临近点的feature
        f_neighbours = f_neighbours.permute((0, 3, 1, 2))  # batch*channel*npoint*nsamples 调整维度
        f_concat = torch.cat([f_neighbours, f_xyz], dim=1)  # 将特征信息和空间信息拼接在一起
        f_pc_agg = self.att_pooling_1(f_concat)  # Batch*channel*npoints*1

        f_xyz = self.mlp2(f_xyz)  # 直接用上次编码好的空间信息再进行一次编码
        f_neighbours = self.gather_neighbour(f_pc_agg.squeeze(-1).permute((0, 2, 1)),
                                             neigh_idx)  # batch*npoint*nsamples*channel
        f_neighbours = f_neighbours.permute((0, 3, 1, 2))  # batch*channel*npoint*nsamples 调整维度
        f_concat = torch.cat([f_neighbours, f_xyz], dim=1)
        f_pc_agg = self.att_pooling_2(f_concat)   #
        return f_pc_agg  #batch*channel*npoint*1

    def relative_pos_encoding(self, xyz, neigh_idx):
        neighbor_xyz = self.gather_neighbour(xyz, neigh_idx)  # batch*npoint*nsamples*3

        xyz_tile = xyz.unsqueeze(2).repeat(1, 1, neigh_idx.shape[-1],
                                           1)  # batch*npoint*nsamples*3  这一步类似广播的操作，使得下一行可以直接相减 这一步的结果是中心点自己的xyz矩阵对应论文中的pi
        relative_xyz = xyz_tile - neighbor_xyz  # batch*npoint*nsamples*3   # 自己坐标减去近邻坐标计算相对坐标
        relative_dis = torch.sqrt(
            torch.sum(torch.pow(relative_xyz, 2), dim=-1, keepdim=True))  # batch*npoint*nsamples*1   # 离中心点的相对距离
        relative_feature = torch.cat([relative_dis, relative_xyz, xyz_tile, neighbor_xyz],
                                     dim=-1)  # batch*npoint*nsamples*10
        return relative_feature  # batch*npoint*nsamples*10

    @staticmethod
    def gather_neighbour(pc, neighbor_idx):  # pc: batch*npoint*channel(xyz或者feature)
        # gather the coordinates or features of neighboring points
        batch_size = pc.shape[0]
        num_points = pc.shape[1]
        d = pc.shape[2]
        index_input = neighbor_idx.reshape(batch_size, -1)  # 这个gather理解起来比较难，要多想想
        features = torch.gather(pc, 1, index_input.unsqueeze(-1).repeat(1, 1, pc.shape[
            2]))  # 从原始点的xyz坐标（或feature）中，找到16个近邻点的坐标（或feature）（注意这个pc矩阵是有序的，其索引值和neighbor_idx有关系）
        features = features.reshape(batch_size, num_points, neighbor_idx.shape[-1],
                                    d)  # batch*npoint*nsamples*channel     # 这里就是40960个点中各个点的16近邻的坐标
        return features  # batch*npoint*nsamples*channel


class Att_pooling(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.fc = nn.Conv2d(d_in, d_in, (1, 1), bias=False)
        self.mlp = nn.Sequential(
            nn.Conv2d(d_in, d_out, kernel_size=(1, 1)),
            nn.BatchNorm2d(d_out),
        )

    def forward(self, feature_set):
        att_activation = self.fc(feature_set)  # 将拼接后的矩阵经过一个全连接加softmax学习一个相同维度的注意力分数
        att_scores = F.softmax(att_activation, dim=3)
        f_agg = feature_set * att_scores  # 进行逐元素相乘
        f_agg = torch.sum(f_agg, dim=3, keepdim=True)  # 求和
        f_agg = self.mlp(f_agg)  # 最后一个mlp调整维度
        return f_agg


class Att_pooling_2(nn.Module):
    def __init__(self, d_in, d_out):
        super(Att_pooling_2, self).__init__()
        self.fc = nn.Conv1d(d_in, d_out, 1, bias=False)
        # self.mlp = pt_utils.Conv1d(d_in, d_out, kernel_size=1, bn=True)
        self.softmax = nn.Softmax(dim =-1)

    def forward(self, feature_set):
        att_activation = self.fc(feature_set)
        # att_scores = F.softmax(att_activation, dim=2)
        att_scores = self.softmax(att_activation)
        f_agg = feature_set * att_scores
        f_agg = torch.sum(f_agg, dim=2, keepdim=True)
        # f_agg = self.mlp(f_agg)
        return f_agg #[B,channel,1]

    # class Att_pooling_2(nn.Module):
    #     def __init__(self, d_in, d_out):
    #         super().__init__()
    #         self.fc = nn.Conv2d(d_in, d_in, (1, 1), bias=False)
    #         self.mlp = pt_utils.Conv2d(d_in, d_out, kernel_size=(1, 1), bn=True)  # 注意力池化里面还有一个mlp可以改变输出的形状
    #
    #     def forward(self, feature_set):
    #         att_activation = self.fc(feature_set)  # 将拼接后的矩阵经过一个全连接加softmax学习一个相同维度的注意力分数
    #         att_scores = F.softmax(att_activation, dim=2)  #[B,channel,npoints,1]
    #         f_agg = feature_set * att_scores  # 进行逐元素相乘
    #         f_agg = torch.sum(f_agg, dim=2, keepdim=True)  # 求和
    #         f_agg = self.mlp(f_agg)  # 最后一个mlp调整维度
    #         return f_agg