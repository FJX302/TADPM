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
from models.mesh_mae import Mesh_encoder
import torch
import timm.models.vision_transformer
from models.pointnet import PointNetEncoder
from timm.models.vision_transformer import PatchEmbed, Block
class MLPRegressor(nn.Module):
    def __init__(self, input_dim, output_dim=9, hidden_dims=[1024, 512, 256]):  # 改为9，因为3(质心)+6(旋转)=9
        super(MLPRegressor, self).__init__()
        
        # 序列处理部分 - 处理 [batch_size, seq_len, input_dim]
        self.sequence_processor = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
        )
        
        # 回归头 - 输出每个时间步的 9 个值 (3个质心坐标 + 6个旋转参数)
        self.regression_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, output_dim)  # 输出9个值
        )
    
    def forward(self, embedding):
        # embedding: [batch_size, seq_len=32, input_dim=1827]
        
        batch_size, seq_len, feat_dim = embedding.shape
        
        # 处理序列中的每个时间步
        processed = self.sequence_processor(embedding)  # [batch_size, 32, 512]
        
        # 对每个时间步独立回归 9 个值
        outputs = self.regression_head(processed)  # [batch_size, 32, 9]
        
        return outputs
class TADPM(nn.Module):
    def __init__(self,args):
        super(TADPM, self).__init__()
        self.encoder = Mesh_encoder(
            decoder_embed_dim=args.decoder_dim,
            masking_ratio=args.mask_ratio,
            encoder_depth=args.encoder_depth,
            num_heads=args.heads,
            channels=args.channels,
            patch_size=args.patch_size,
            embed_dim=args.dim,
            decoder_num_heads=args.decoder_num_heads,
            decoder_depth=args.decoder_depth,
        )
        #self.regressor = diffuse(1827)
        # self.regressor = nn.Sequential(
        #     nn.Linear(1827, 1024),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout(0.1),
        #     nn.Linear(1024, 512),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(512, 256),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(256, 6)
        # )
        # 替换扩散模型为MLPRegressor
        self.regressor = MLPRegressor(
            input_dim=1827,  # embedding的维度
            output_dim=9,    # 输出6DOF
            hidden_dims=[1024, 512, 256]  # 隐藏层维度
        )
        embed_dim = args.dim
        self.embed_dim = embed_dim
        self.global_encoder = PointNetEncoder()
        self.pos_embedding = nn.Parameter(torch.randn(1, 32, embed_dim+32))
        self.centroid_embedding = nn.Linear(3,32)
        self.ln = nn.LayerNorm(1827)
        self.bn1 = nn.BatchNorm1d(800)
        self.bn2 = nn.BatchNorm1d(1827)
        self.blocks = nn.ModuleList([
            Block(embed_dim+32, 8, qkv_bias=True)
            for i in range(12)])
        self.initialze_weights()
        if args.encoder_checkpoint != '':
            checkpoint = torch.load(args.encoder_checkpoint)['model']
            new_state_dict = OrderedDict()
            for k, v in checkpoint.items():
                name = k.replace('module.', '')
                new_state_dict[name] = v
            self.encoder.load_state_dict(new_state_dict, strict=False)
    
    def initialze_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Conv1d):
                nn.init.xavier_uniform_(layer.weight)
        
    def forward(self,faces, feats, centers, Fs, cordinates, centroid, points, gt_6dof=None):
        '''
        points [bs,32,2048,3]
        '''
        bs = faces.shape[0]
        n = faces.shape[1]
        encodings = []
        for i in range(n):
            encoding = self.encoder(faces[:,i],feats[:,i],centers[:,i],Fs[:,i],cordinates[:,i])
            encodings.append(encoding)
        embedding = torch.stack(encodings,dim=1)  #[bs,32,768]
        embedding = torch.cat([self.centroid_embedding(centroid),embedding],dim=-1)
        trans_feature = embedding + self.pos_embedding
        for blk in self.blocks:
            trans_feature = blk(trans_feature)
        global_points = rearrange(points,'b n p c -> b c (n p)')
        global_embedding = self.global_encoder(global_points).unsqueeze(1).repeat(1,n,1)
        embedding = torch.cat([global_embedding,trans_feature,centroid],dim=-1)
        embedding = self.ln(embedding)
        # dofs = self.regressor(gt_6dof,embedding)
        dofs = self.regressor(embedding)
        return dofs

 