import torch
import torch.nn as nn
import torch.nn.functional as F
from time import time
import numpy as np

def timeit(tag, t):
    print("{}: {}s".format(tag, time() - t))
    return time()

def pc_normalize(pc):
    l = pc.shape[0]
    centroid = np.mean(pc, axis=0)
    pc = pc - centroid
    m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
    pc = pc / m
    return pc

def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.

    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst

    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

def farthest_point_sample(xyz, npoint):
    """
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

def query_ball_point(radius, nsample, xyz, new_xyz):
    """
    Input:
        radius: local region radius
        nsample: max sample number in local region
        xyz: all points, [B, N, 3]
        new_xyz: query points, [B, S, 3]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx

def sample_and_group(npoint, radius, nsample, xyz, points, returnfps=False):
    """
    Input:
        npoint:
        radius:
        nsample:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, npoint, nsample, 3]
        new_points: sampled points data, [B, npoint, nsample, 3+D]
    """
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint) # [B, npoint, C]
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx) # [B, npoint, nsample, C]
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1) # [B, npoint, nsample, C+D]
    else:
        new_points = grouped_xyz_norm
    if returnfps:
        return new_xyz, new_points, grouped_xyz, fps_idx
    else:
        return new_xyz, new_points

def sample_and_group_all(xyz, points):
    """
    Input:
        xyz: input points position data, [B, N, 3]
        points: input points data, [B, N, D]
    Return:
        new_xyz: sampled points position data, [B, 1, 3]
        new_points: sampled points data, [B, 1, N, 3+D]
    """
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points

class PointNetSetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all
        self.cbam_attention = CBAMWithECA(last_channel)

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)
        new_points = new_points.permute(0, 3, 2, 1)

        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))

        new_points = torch.max(new_points, 2)[0]
        new_points = self.cbam_attention(new_points)
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points

class ECAAttention(nn.Module):
    def __init__(self, channels, gamma=2, b=1):
        super(ECAAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)  # 修改为一维池化
        self.channels = channels
        self.gamma = gamma
        self.b = b
        self.conv = nn.Conv1d(1, 1, kernel_size=self._get_kernel_size(), padding=(self._get_kernel_size() - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        
    def _get_kernel_size(self):
        k = int((self.channels / self.gamma) ** 0.5)
        k = k + self.b if k % 2 == 0 else k
        return k

    def forward(self, x):
        y = self.avg_pool(x)  # [B, C, 1]
        y = y.squeeze(-1).unsqueeze(-1)  # [B, C, 1]
        y = self.conv(y)  # [B, C, 1]
        y = self.sigmoid(y)  # [B, C, 1]
        y = y.expand_as(x)  # [B, C, N]
        return x * y
#     def __init__(self, channels, gamma=2, b=1):
#         super(ECAAttention, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.channels = channels
#         self.gamma = gamma
#         self.b = b
#         self.conv = nn.Conv1d(1, 1, kernel_size=self._get_kernel_size(), padding=(self._get_kernel_size() - 1) // 2, bias=False)
#         self.sigmoid = nn.Sigmoid()

#     def _get_kernel_size(self):
#         k = int((self.channels / self.gamma) ** 0.5)
#         k = k + self.b if k % 2 == 0 else k
#         return k

#     def forward(self, x):
#         y = self.avg_pool(x)
#         y = y.squeeze(-1).squeeze(-1).unsqueeze(-1)
#         y = self.conv(y)
#         y = self.sigmoid(y)
#         y = y.expand_as(x)
#         return x * y


class ChannelAttention(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(num_channels, num_channels // reduction_ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(num_channels // reduction_ratio, num_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return out

class SpatialAttention(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAttention, self).__init__()
        # 使用1x1卷积来计算每个点的注意力权重
        self.conv = nn.Conv1d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x 的形状为 [B, C, N]，其中 B 是批次大小，C 是通道数，N 是点的数量
        batch_size, channel_num, point_num = x.size()
        
        # 计算每个点的注意力权重
        attention_weights = self.conv(x)  # [B, 1, N]
        attention_weights = self.sigmoid(attention_weights)  # [B, 1, N]

        # 将注意力权重应用于原始特征
        attended_features = x * attention_weights  # [B, C, N]

        return attention_weights

class CBAM(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(num_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x

class CBAMWithECA(nn.Module):
    def __init__(self, channels, reduction_ratio=16, kernel_size=7, gamma=2, b=1):
        super(CBAMWithECA, self).__init__()
        self.spatial_attention = SpatialAttention(channels)
        self.eca_attention = ECAAttention(channels, gamma, b)

    def forward(self, x):
        x = x * self.spatial_attention(x)
        x = self.eca_attention(x)
        return x

class SGEAttention(nn.Module):
    def __init__(self, num_channels, reduction_ratio=16):
        super(SGEAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(num_channels, num_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv1d(num_channels // reduction_ratio, num_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.conv = nn.Conv1d(num_channels, num_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        normalized_x = F.normalize(x, p=2, dim=1)
        attention_weights = self.fc(self.avg_pool(normalized_x))
        out = x * attention_weights
        out = self.conv(out)
        out = self.sigmoid(out)  # [B, 1, N]
        # 将注意力权重应用于原始特征
        out = x * out  # [B, C, N]
        return out
class PointNetSetAbstractionMsg(nn.Module):
    def __init__(self, npoint, radii, nsamples, in_channel, mlps, use_xyz=True):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radii = radii
        self.nsamples = nsamples
        self.use_xyz = use_xyz

        self.mlps_convs = nn.ModuleList()
        self.mlps_bns = nn.ModuleList()

        for i in range(len(radii)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3 if use_xyz else in_channel
            for out_channel in mlps[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.mlps_convs.append(convs)
            self.mlps_bns.append(bns)

        last_channel_sum = sum([mlps[i][-1] for i in range(len(radii))])
        self.attention = CBAMWithECA(last_channel_sum)

    def forward(self, xyz, points):
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint

        new_xyz = index_points(xyz, farthest_point_sample(xyz, S))
        new_points_list = []

        for i in range(len(self.radii)):
            radius = self.radii[i]
            K = self.nsamples[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

            if points is not None:
                grouped_points = index_points(points, group_idx)
                if self.use_xyz:
                    grouped_points = torch.cat([grouped_points, grouped_xyz_norm], dim=-1)
            else:
                grouped_points = grouped_xyz_norm

            grouped_points = grouped_points.permute(0, 3, 2, 1)

            for j in range(len(self.mlps_convs[i])):
                conv = self.mlps_convs[i][j]
                bn = self.mlps_bns[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))

            new_points = torch.max(grouped_points, 2)[0]
            new_points_list.append(new_points)

        new_points_concat = torch.cat(new_points_list, dim=1)
        new_points_concat = self.attention(new_points_concat)
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points_concat

class SpatialAttention2(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAttention2, self).__init__()
        # 使用1x1卷积来计算每个点的注意力权重
        self.conv = nn.Conv1d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x 的形状为 [B, C, N]，其中 B 是批次大小，C 是通道数，N 是点的数量
        batch_size, channel_num, point_num = x.size()
        
        # 计算每个点的注意力权重
        attention_weights = self.conv(x)  # [B, 1, N]
        attention_weights = self.sigmoid(attention_weights)  # [B, 1, N]

        # 将注意力权重应用于原始特征
        attended_features = x * attention_weights  # [B, C, N]

        return attended_features

class PointNetFeaturePropagation(nn.Module):
    def __init__(self, in_channel, mlp):
        super(PointNetFeaturePropagation, self).__init__()
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv1d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm1d(out_channel))
            last_channel = out_channel
        #self.spatial_attention = SpatialAttention2(last_channel)

    def forward(self, xyz1, xyz2, points1, points2):
        xyz1 = xyz1.permute(0, 2, 1)
        xyz2 = xyz2.permute(0, 2, 1)

        points2 = points2.permute(0, 2, 1)
        B, N, C = xyz1.shape
        _, S, _ = xyz2.shape

        if S == 1:
            interpolated_points = points2.repeat(1, N, 1)
        else:
            dists = square_distance(xyz1, xyz2)
            dists, idx = dists.sort(dim=-1)
            dists, idx = dists[:, :, :3], idx[:, :, :3]

            dist_recip = 1.0 / (dists + 1e-8)
            norm = torch.sum(dist_recip, dim=2, keepdim=True)
            weight = dist_recip / norm
            interpolated_points = torch.sum(index_points(points2, idx) * weight.view(B, N, 3, 1), dim=2)

        if points1 is not None:
            points1 = points1.permute(0, 2, 1)
            new_points = torch.cat([points1, interpolated_points], dim=-1)
        else:
            new_points = interpolated_points

        #new_points = self.spatial_attention(new_points)
        new_points = new_points.permute(0, 2, 1)
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        return new_points