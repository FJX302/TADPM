import torch
from torch import nn
import torch.nn.functional as F
from einops import repeat
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import copy
from collections import OrderedDict
from models.diffusion import diffuse
import numpy as np
import math
from functools import partial
from models.mesh_mae1 import Mesh_encoder
import torch
import timm.models.vision_transformer
from models.pointnet import PointNetEncoder
from timm.models.vision_transformer import PatchEmbed, Block




class TADPM(nn.Module):
    def __init__(self, args):
        super(TADPM, self).__init__()
        self.encoder = Mesh_encoder(
            masking_ratio=args.mask_ratio,
            channels=args.channels,
            num_heads=args.heads,
            encoder_depth=args.encoder_depth,
            embed_dim=args.dim,
            decoder_num_heads=args.decoder_num_heads,
            decoder_depth=args.decoder_depth,
            decoder_embed_dim=args.decoder_dim,
            drop_path=0.1,
            patch_size=args.patch_size,
            norm_layer=nn.LayerNorm,
            k=20  # 假设 k 是固定的
        )
        self.regressor = diffuse(1827)
        self.embed_dim = args.dim
        self.global_encoder = PointNetEncoder()
        self.pos_embedding = nn.Parameter(torch.randn(1, 32, self.embed_dim + 32))
        self.centroid_embedding = nn.Linear(3, 32)
        self.ln = nn.LayerNorm(1827)
        self.bn1 = nn.BatchNorm1d(800)
        self.bn2 = nn.BatchNorm1d(1827)
        
        self.blocks = nn.ModuleList([
            Block(self.embed_dim + 32, 8, qkv_bias=True)
            for i in range(12)])
        self.initialize_weights()

    def initialize_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Conv1d):
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, faces, feats, centers, Fs, coordinates, centroid, points, gt_6dof=None):
        bs = faces.shape[0]
        n = faces.shape[1]
        encodings = []
        for i in range(n):
            # 解包 Mesh_encoder 的返回值，只保留 tokens
            output = self.encoder(faces[:, i], feats[:, i], centers[:, i], Fs[:, i], coordinates[:, i])
            if isinstance(output, tuple) and len(output) > 0:
                tokens = output[0]  # 只取第一个返回值
            else:
                tokens = output  # 如果不是元组，则直接使用输出
            encodings.append(tokens)

        # 确保 encodings 是一个包含张量的列表
        embedding = torch.stack(encodings, dim=1)  # [bs, 32, 768]

        # 继续后续的计算...
        embedding = torch.cat([self.centroid_embedding(centroid), embedding], dim=-1)
        trans_feature = embedding + self.pos_embedding

        for blk in self.blocks:
            trans_feature = blk(trans_feature)

        global_points = rearrange(points, 'b n p c -> b c (n p)')
        global_embedding = self.global_encoder(global_points).unsqueeze(1).repeat(1, n, 1)
        embedding = torch.cat([global_embedding, trans_feature, centroid], dim=-1)
        embedding = self.ln(embedding)
        dofs = self.regressor(gt_6dof, embedding)
        return dofs

 