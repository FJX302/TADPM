import torch
from torch import nn
import torch.nn.functional as F
from einops import repeat
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from chamfer_dist import ChamferDistanceL1
import copy
import numpy as np
import math
from functools import partial
import torch
import timm.models.vision_transformer
import open3d as o3d

from timm.models.vision_transformer import PatchEmbed, Block

    
#LinearAttention 通过线性化注意力计算，减少了计算复杂度，提高了模型的效率
class LinearAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, qkv_bias=True, norm_layer=nn.LayerNorm):
        super(LinearAttentionBlock, self).__init__()
        self.norm1 = norm_layer(embed_dim)
        self.attn = LinearAttention(embed_dim, num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class LinearAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, qkv_bias=True):
        super(LinearAttention, self).__init__()
        self.num_heads = num_heads
        head_dim = embed_dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Linear Attention
        q = q * self.scale
        kv = torch.einsum('bhnd,bhmd->bhnm', k, v)
        qkv = torch.einsum('bhnd,bhnm->bhdm', q, kv)
        x = qkv.contiguous().view(B, N, C)
        x = self.proj(x)
        return x

def get_graph_feature(x, k=20, idx=None, pos=None, edge_function='global'):
   
    batch_size, num_points, num_dims = x.size()  # 注意这里 x 的形状已经是 (batch_size, num_points, num_dims)

    if idx is None:
        if pos is None:
            idx = knn(x, k=k)  # (batch_size, num_points, k)
        else:
            idx = knn(pos, k=k)  # (batch_size, num_points, k)

    device = x.device
    idx_org = idx

    # 扩展 idx 以匹配 x 的形状
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)

    # 使用 gather 提取 K-近邻特征
    feature = x.view(batch_size * num_points, num_dims)[idx, :]  # (batch_size * num_points * k, num_dims)
    feature = feature.view(batch_size, num_points, k, num_dims)  # (batch_size, num_points, k, num_dims)
    # 扩展 x 以匹配 feature 的形状
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)  # (batch_size, num_points, k, num_dims)

    if edge_function == 'global':
        feature = feature.permute(0, 3, 1, 2).contiguous()  # (batch_size, num_dims, num_points, k)
    elif edge_function == 'local':
        feature = (feature - x).permute(0, 3, 1, 2).contiguous()  # (batch_size, num_dims, num_points, k)
    elif edge_function == 'local_global':
        feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()  # (batch_size, 2*num_dims, num_points, k)

    return feature, idx_org

class EdgeGraphConvBlock(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels, edge_function, k=32):
        super(EdgeGraphConvBlock, self).__init__()
        self.edge_function = edge_function
        self.k = k
        if edge_function not in ["global", "local", "local_global"]:
            raise ValueError(
                f'Edge Function {edge_function} is not allowed')
        
        # 动态设置 in_channels
        if edge_function == "local_global":
            self.in_channels = in_channels * 2
        else:
            self.in_channels = in_channels
        
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels, track_running_stats=False),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=False),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x, pos=None, idx=None):
        x_t = x.transpose(2, 1)
        if pos is None:
            pos = x
        pos_t = pos.transpose(2, 1)
        out, idx = get_graph_feature(x_t, edge_function=self.edge_function, k=self.k, idx=None, pos=pos_t)
        out = self.conv(out)
        out = out.max(dim=-1, keepdim=False)[0]  # (batch_size, num_channels, num_points)
        out = out.transpose(2, 1)  # (batch_size, num_points, num_channels)
        return out, idx

def knn(x, k=20):
    x_t = x.transpose(2, 1)  # (batch_size, num_points, num_dims)
    pairwise_distance = torch.cdist(x_t, x_t, p=2)  # (batch_size, num_points, num_points)
    idx = pairwise_distance.topk(k=k + 1, dim=-1, largest=False)[1][:, :, 1:]  # (batch_size, num_points, k)
    return idx

class Mesh_mae(nn.Module):
    def __init__(self, masking_ratio=0.75, channels=13, num_heads=12, encoder_depth=12, embed_dim=768,
                 decoder_num_heads=16, decoder_depth=6, decoder_embed_dim=512,
                 patch_size=64, norm_layer=nn.LayerNorm, weight=0.2, drop_path=0.1, k=20):
        super(Mesh_mae, self).__init__()
        self.num_patches = 256
        self.weight = weight
        self.masking_ratio = masking_ratio
        self.embed_dim = embed_dim 

        # Instantiate the Mesh_Encoder with all parameters
        self.encoder = Mesh_encoder(masking_ratio=masking_ratio, channels=channels, num_heads=num_heads,
                                    encoder_depth=encoder_depth, embed_dim=embed_dim, drop_path=drop_path,
                                    patch_size=patch_size, norm_layer=norm_layer, k=k)

        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio=4, qkv_bias=True, norm_layer=norm_layer)
            for i in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)

        # Output layers
        self.to_pointsnew = nn.Linear(decoder_embed_dim, 45 * 3)
        self.to_features = nn.Linear(decoder_embed_dim, 64 * channels)

        # Loss function
        self.build_loss_func()
        self.initialize_weights()

        # Decoder positional embeddings
        self.decoer_pos_embedding = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, decoder_embed_dim)
        )
        self.decoder_cls_token_pos = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

    def build_loss_func(self):
        self.loss_func_cdl1 = ChamferDistanceL1().cuda()

    def initialize_weights(self):
        torch.nn.init.normal_(self.mask_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, faces, feats, centers, Fs, coordinates):
        minFs = min(Fs)
        min_patch_number = int(minFs / 64)

        batch, channel, num_patches, *_ = feats.shape

        # Get the center of each patch
        center_of_patches = torch.sum(centers, dim=2) / 64

        # Encode the input using Mesh_Encoder and get idx
        tokens, idx = self.encoder(faces, feats, centers, Fs, coordinates)

        # Masking
        num_masked = int(self.masking_ratio * min_patch_number)
        rand_indices = torch.rand(batch, min_patch_number).argsort(dim=-1).cuda()
        masked_indices, unmasked_indices = rand_indices[:, :num_masked], rand_indices[:, num_masked:]

        # Get the unmasked tokens to be encoded
        batch_range = torch.arange(batch)[:, None]
        tokens_unmasked = tokens[batch_range, unmasked_indices]

        # Add class token to the unmasked tokens
        #cls_tokens = self.encoder.cls_token.expand(batch, -1, -1)
        if tokens_unmasked.dim() == 2:
        # If tokens_unmasked is 2D, it means we lost the embed_dim dimension.
        # We need to ensure that tokens has the correct shape [batch, num_patches, embed_dim].
        # If tokens is 3D, tokens_unmasked should also be 3D.
            tokens_unmasked = tokens_unmasked.unsqueeze(-1).expand(-1, -1, self.embed_dim)

    # Add class token to the unmasked tokens
        cls_tokens = self.encoder.cls_token.expand(batch, -1, self.embed_dim)  # 使用 self.embed_dim
        tokens_unmasked = torch.cat((tokens_unmasked, cls_tokens), dim=1)
        
    
        

        # Pass through the decoder
        decoder_tokens = self.decoder_embed(tokens_unmasked)
        mask_tokens = self.mask_token.repeat(batch, num_masked, 1)
        decoder_tokens = torch.cat((mask_tokens, decoder_tokens), dim=1)

        # Add positional embeddings to the decoder tokens
        decoder_pos_emb = self.decoer_pos_embedding(center_of_patches)
        decoder_cls_token_pos = self.decoder_cls_token_pos.repeat(batch, 1, 1)
        decoder_pos_emb = torch.cat((decoder_pos_emb[batch_range, masked_indices],
                                     decoder_pos_emb[batch_range, unmasked_indices], decoder_cls_token_pos), dim=1)
        decoder_tokens = decoder_tokens + decoder_pos_emb

        # Pass through the decoder blocks
        for blk in self.decoder_blocks:
            decoder_tokens = blk(decoder_tokens)
        decoded_tokens = self.decoder_norm(decoder_tokens)

        # Splice out the mask tokens and project to vertex coordinates and features
        recovered_tokens = decoded_tokens[:, :num_masked]
        pred_vertices_coordinates = self.to_pointsnew(recovered_tokens)
        pred_vertices_coordinates = torch.reshape(pred_vertices_coordinates, (batch, num_masked, 45, 3)).contiguous()

        # Add the center of the masked patches to the predicted coordinates
        center = torch.sum(centers[batch_range, masked_indices], dim=2) / 64
        pred_vertices_coordinates = pred_vertices_coordinates + center.unsqueeze(2).repeat(1, 1, 45, 1)
        pred_vertices_coordinates = torch.reshape(pred_vertices_coordinates, (batch * num_masked, 45, 3)).contiguous()

        # Get the masked feature patches
        cordinates_patches = coordinates[batch_range, masked_indices]
        cordinates_patches = torch.reshape(cordinates_patches, (batch, num_masked, -1, 3)).contiguous()
        cordinates_unique = torch.unique(cordinates_patches, dim=2)
        cordinates_unique = torch.reshape(cordinates_unique, (batch * num_masked, -1, 3)).contiguous()
        masked_feats_patches = feats[batch_range, :, masked_indices]

        # Predict face features
        pred_faces_features = self.to_features(recovered_tokens)
        pred_faces_features = torch.reshape(pred_faces_features, (batch, num_masked, channel, 64))

        # Calculate reconstruction loss
        shape_con_loss = self.loss_func_cdl1(pred_vertices_coordinates, cordinates_unique)
        feats_con_loss = F.mse_loss(pred_faces_features, masked_feats_patches)
        loss = feats_con_loss + self.weight * shape_con_loss

        return loss, idx  # 返回损失和最近邻索引

# class DynamicPatchEmbedding(nn.Module):
#     def __init__(self, channels, embed_dim):
#         super(DynamicPatchEmbedding, self).__init__()
#         self.channels = channels
#         self.embed_dim = embed_dim
#         # 线性层用于将特征映射到嵌入空间
#         #self.linear = nn.Linear(channels, embed_dim)
#         #self.norm = nn.LayerNorm(embed_dim)

#     def forward(self, x, e):
#         """
#         x: 输入张量，形状为 (batch_size, channels, num_patches, patch_size)
#         """
#         B, C, N, P = x.shape  # 获取输入张量的形状
#         print(x.shape)
#         # # 将特征重新排列为 (batch_size, num_patches, channels * patch_size)
#         # x = rearrange(x, 'b c n p -> b n (p c)')
#         # # 线性变换
#         # x = nn.Linear(13 * P, e)
#         # # 归一化
#         # x = nn.LayerNorm(e)
#         patch_embedding = nn.Sequential(
#             Rearrange('b c h p -> b h (p c)', p=P),
#             nn.Linear(13 * P, e),
#             nn.LayerNorm(e)
#         )
#         device = next(self.parameters()).device
#         x = x.to(device)
#         x = patch_embedding(x)
#         return x    

class Mesh_encoder(nn.Module):
    def __init__(self, masking_ratio=0.75, channels=13, num_heads=12, encoder_depth=12, embed_dim=768,
                 decoder_num_heads=16, decoder_depth=6, decoder_embed_dim=512, drop_path=0.1,
                 patch_size=64, norm_layer=nn.LayerNorm, k=20):
        super(Mesh_encoder, self).__init__()
        patch_dim = channels
        self.num_patches = 256
        self.to_patch_embedding16 = nn.Sequential(
            Rearrange('b c h p -> b h (p c)', p=16),
            nn.Linear(patch_dim * 16, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        self.to_patch_embedding64 = nn.Sequential(
            Rearrange('b c h p -> b h (p c)', p=64),
            nn.Linear(patch_dim * 64, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        self.to_patch_embedding256 = nn.Sequential(
            Rearrange('b c h p -> b h (p c)', p=256),
            nn.Linear(patch_dim * 256, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        # 初始化动态 Patch Embedding 模块
        #self.dynamic_patch_embedding = DynamicPatchEmbedding(channels, embed_dim)
        # 启用多尺度特征融合模块
        #self.to_patch_embedding = MultiScalePatchEmbedding(channels=channels, embed_dim=embed_dim, scales=[4, 8, 16])
        self.dim = embed_dim
        self.masking_ratio = masking_ratio
        # MAE encoder specifics
        self.blocks = nn.ModuleList([
            LinearAttentionBlock(embed_dim, num_heads, mlp_ratio=4, qkv_bias=True, norm_layer=norm_layer)
            for i in range(encoder_depth)])
        self.norm = norm_layer(embed_dim)
        self.pos_embedding = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim)
        )

        self.max_pooling = nn.MaxPool2d((64, 1))
        self.max_pooling2 = nn.MaxPool2d((256, 1))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token_pos = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.edge_conv = EdgeGraphConvBlock(embed_dim, embed_dim, embed_dim, edge_function='local_global', k=k)

        # 线性层用于将拼接后的特征映射回原始嵌入维度
        #self.fusion_linear = nn.Linear(embed_dim * 2, embed_dim)
        self.fusion_linear = nn.Linear(2 * embed_dim, embed_dim)
        self.initialize_weights()

    def initialize_weights(self):
        torch.nn.init.normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, faces, feats, centers, Fs, coordinates):
        feats_patches = feats
        centers_patches = centers

        # 计算每个 patch 的中心位置
        center_of_patches = torch.sum(centers_patches, dim=2) / 64
        center_of_patches = (center_of_patches - center_of_patches.mean(dim=1, keepdim=True)) / (center_of_patches.std(dim=1, keepdim=True) + 1e-8)
        pos_emb = self.pos_embedding(center_of_patches)

        batch, channel, num_patches, patch_size = feats_patches.shape
        tokens = self.to_patch_embedding64(feats_patches)

        # 调整 coordinates 的形状
        coordinates = coordinates[:, :, 0, :3]  # 选择每个点的第一个 patch 的 3D 坐标
        # 应用边缘卷积
        tokens_edge, idx = self.edge_conv(tokens.transpose(2, 1), pos=coordinates, idx=None) 
        # 多尺度特征提取
        multi_scale_tokens = []
        scales = [16, 64, 256]  # 定义不同尺度
        for scale in scales:
            # 对特征进行降采样或升采样
            if scale < patch_size:
                # 降采样
                feats_resampled = F.interpolate(feats_patches, size=(num_patches, scale), mode='nearest')
                # 提取特征
                tokens_other = self.to_patch_embedding16(feats_resampled)
            elif scale > patch_size:
                # 升采样
                feats_resampled = F.interpolate(feats_patches, size=(num_patches, scale), mode='nearest')
                # 提取特征
                tokens_other = self.to_patch_embedding256(feats_resampled)
            else:
                # 不改变尺度
                feats_resampled = feats_patches
                # 提取特征
                tokens_other = self.to_patch_embedding64(feats_resampled)
                #continue

            
            # 融合多尺度特征
            #tokens = torch.cat((tokens_other, tokens), dim=-1)
            tokens = tokens + tokens_other
            multi_scale_tokens.append(tokens)

        
        #tokens_fused = self.fusion_linear(tokens_fused)

        # 添加位置嵌入
        tokens_fused = tokens + pos_emb
        
        tokens_fused = torch.cat((tokens_fused, tokens_edge), dim=-1)
        # 使用线性层将拼接后的特征映射回原始嵌入维度
        tokens_fused = self.fusion_linear(tokens_fused)

        for blk in self.blocks:
            tokens_fused = blk(tokens_fused)
        x = self.norm(tokens_fused)
        zero_tokens = torch.zeros((batch, 256 - num_patches, self.dim), dtype=torch.float32).cuda()
        tokens = torch.cat((x, zero_tokens), dim=1)
        tokens = self.max_pooling2(tokens).squeeze(1)
       
        return tokens, idx
