import torch
import os
import sys
from torch.autograd import Variable
import argparse
import copy
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR
import numpy as np
import torch.nn as nn
import torch.utils.data as data
from transformers import AdamW, get_linear_schedule_with_warmup, get_constant_schedule, get_cosine_schedule_with_warmup
import time
from sklearn.manifold import TSNE
import matplotlib
import vedo
from pytorch3d.transforms import Transform3d
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import random
import trimesh
import torch.nn.functional as F
from pytorch3d.loss import chamfer_distance
from scipy.spatial.transform import Rotation
from einops import rearrange, repeat
from pytorch3d.transforms import rotation_6d_to_matrix
from dataset.dataset import FullTeethDataset
from models.tadpm import TADPM
from models.util import progress_bar
from torch.utils.data import DataLoader
from tqdm import tqdm
import open3d as o3d
import pickle 
import math
torch.cuda.empty_cache()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'

def seed_torch(seed=12):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    
def calculate_rotation_error(predicted_rotations, ground_truth_rotations):
   
    batch_size = predicted_rotations.shape[0]
    errors = []
    
    for i in range(batch_size):
        gt_rotation = ground_truth_rotations[i]
        pred_rotation = predicted_rotations[i]
        
        # 检查矩阵是否为奇异矩阵
        if torch.det(gt_rotation) != 0:
            try:
                relative_rotation = torch.mm(torch.inverse(gt_rotation), pred_rotation)
                trace = torch.trace(relative_rotation)
                cos_theta = (trace - 1) / 2
                cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
                angle = torch.acos(cos_theta) * 180 / math.pi
                errors.append(angle.item())
            except torch._C._LinAlgError:
                continue
        else:
            continue
    
    if len(errors) > 0:
        mean_total_error = sum(errors) / len(errors)
    else:
        mean_total_error = 0.0
    
    return torch.tensor(errors, dtype=torch.float32), mean_total_error

def check_zero_points(points):
    zero_points = (points == 0).all(dim=-1).sum().item()
    return zero_point
def cosine_similarity(P, T):

    P_flat = P.view(P.shape[0], -1)  # 展平成 (N, 9)
    T_flat = T.view(T.shape[0], -1)  # 展平成 (N, 9)
    dot_product = torch.sum(P_flat * T_flat, dim=1)
    norm_P = torch.norm(P_flat, dim=1)
    norm_T = torch.norm(T_flat, dim=1)

    # 检查零向量
    zero_mask = (norm_P == 0) | (norm_T == 0)
    cos_sim = torch.zeros_like(dot_product)
    non_zero_mask = ~zero_mask
    cos_sim[non_zero_mask] = dot_product[non_zero_mask] / (norm_P[non_zero_mask] * norm_T[non_zero_mask])

    return cos_sim
def chamfer_distance(predicted_points, target_points):
    
    # 计算成对距离矩阵，形状为 [B, N, M]
    dist_matrix = torch.cdist(predicted_points, target_points, p=2.0)
    
    # 计算从 predicted_points 到 target_points 的最近邻距离
    dist_to_target, _ = dist_matrix.min(dim=2)  # 形状为 [B, N]
    dist_to_target = dist_to_target.mean(dim=1)  # 形状为 [B]
    
    # 计算从 target_points 到 predicted_points 的最近邻距离
    dist_to_predicted, _ = dist_matrix.min(dim=1)  # 形状为 [B, M]
    dist_to_predicted = dist_to_predicted.mean(dim=1)  # 形状为 [B]
    
    # Chamfer 距离是两部分的和
    cd = dist_to_target.mean(dim=-1) + dist_to_predicted.mean(dim=-1)
    
    return cd
def filter_zero_matrices(indices, paramroot):
    filtered_indices = []
    for index in indices:
        ground_truth_rotations_path = os.path.join(paramroot, f'{index}.pkl')
        with open(ground_truth_rotations_path, 'rb') as f:
            ground_truth_rotations = torch.load(f)
        if not torch.allclose(ground_truth_rotations, torch.zeros_like(ground_truth_rotations)):
            filtered_indices.append(index)
    return filtered_indices



def test(net, names, optimizer, scheduler, test_dataset,args, autoencoder=None):
    net.eval()
    if autoencoder!=None:
        autoencoder.eval()
    running_loss = 0
    n_samples = 0
    running_rotation_error = 0
    running_add = 0
    running_cos_sim = 0  #余弦相似度
    running_translation_error = 0  #平移误差
    # 读取 test.txt 文件中的索引
    with open('/root/autodl-tmp/test.txt', 'r') as f:
        test_indices = [line.strip() for line in f.readlines()]
    save_path = os.path.join(args.saveroot, names, 'points.txt')
    matrix_save_path = os.path.join(args.saveroot, names, 'matrices.txt')
    save_first_data = True  # 标志变量，用于控制是否保存第一个数据的点集
    save_first_data1 = True
    for it, (feats_patch, center_patch, coordinate_patch, face_patch, np_Fs, index, before_points, after_points, centroid,after_centroid,masks, quaterion) in enumerate(
            test_dataset):
        faces = face_patch.cuda()
        feats = feats_patch.to(torch.float32).cuda()
        centers = center_patch.to(torch.float32).cuda()
        Fs = np_Fs.cuda()
        cordinates = coordinate_patch.to(torch.float32).cuda()
        before_points = before_points.to(torch.float32).cuda()
        after_points = after_points.to(torch.float32).cuda()
        centroid = centroid.to(torch.float32).cuda()
        after_centroid = after_centroid.to(torch.float32).cuda()
        
        masks = masks.cuda()
        n_samples += faces.shape[0]

        with torch.no_grad():
            outputs = net(faces, feats, centers, Fs, cordinates, centroid, before_points).to(torch.float32).cuda()
            predicted_centroid = outputs[:,:,:3]  #预测的质心坐标

            dofs = rearrange(outputs[:,:,3:],'b n c -> (b n) c')
            criterion = nn.MSELoss(reduction='none')
            rot_matrix = rotation_6d_to_matrix(dofs)
            
            # 从 .pkl 文件中读取地面真值旋转矩阵
            # 获取当前批次的索引
            current_index = test_indices[it]
            ground_truth_rotations_path = os.path.join(args.paramroot, f'{current_index}.pkl')
            with open(ground_truth_rotations_path, 'rb') as f:
                ground_truth_rotations = torch.load(f)
                ground_truth_rotations = ground_truth_rotations.clone().detach().float()

            num_matrices = ground_truth_rotations.shape[0]
            mean_errors_per_matrix, _ = calculate_rotation_error(rot_matrix.cpu(), ground_truth_rotations)
            sample_mean_rotation_error = mean_errors_per_matrix.mean().item()
            running_rotation_error += sample_mean_rotation_error * faces.size(0)


            predicted_points = rearrange(before_points - centroid.unsqueeze(2),'b n p c -> (b n) p c')
            predicted_points = torch.bmm(predicted_points,rot_matrix)
            predicted_points = predicted_points + rearrange(predicted_centroid,'b n c->(b n) c').unsqueeze(1)
            after_points = rearrange(after_points,'b n p c -> (b n) p c')
           
            #逐点平均距离
            add = criterion(predicted_points,after_points).sum(dim=(0,1))
            add = add.mean()/512
            running_add += add.item()
           
            # 计算余弦相似度
            cos_sim = cosine_similarity(rot_matrix, ground_truth_rotations.cuda())
            cos_sim = cos_sim.mean()
            running_cos_sim += cos_sim.sum().item()
            
            #计算平均平移误差
            trans_error = torch.sum(torch.sum(F.smooth_l1_loss((predicted_centroid-centroid), (after_centroid-centroid), reduction= "none"), dim=-1)) / predicted_centroid.shape[0]
            running_translation_error += trans_error.item()
            
            print('faces.shape',faces.shape)
            #损失
            loss = criterion(predicted_points,after_points).sum(dim=(1,2))
            loss = 0.001*(loss * masks.flatten()).sum()
            running_loss += loss.item() * faces.size(0)
            
            avg_loss = running_loss / n_samples
            avg_rotation_error = running_rotation_error / n_samples
            avg_add = running_add / n_samples
            avg_cos_sim = running_cos_sim / n_samples  # 新增：平均余弦相似度
            avg_translation_error = running_translation_error / n_samples 
            progress_bar(it, len(test_dataset), f'Test Loss: {avg_loss:.3f}, Mean Rotation Error: {avg_rotation_error:.4f}, ADD: {avg_add:.4f},Avg Cos Sim: {avg_cos_sim:.4f}, Avg Tran Error: {avg_translation_error:.4f}')
            tmp = f'Test Loss: {avg_loss:.3f}, Mean Rotation Error: {avg_rotation_error:.4f}, ADD: {avg_add:.4f},Avg Cos Sim: {avg_cos_sim:.4f}, Avg Tran Error: {avg_translation_error:.4f}'
            with open(os.path.join(args.saveroot, names, 'log1.txt'), 'a') as f:
                f.write(tmp+'\n')
            
    test_loss = running_loss / n_samples
    mean_rotation_error = running_rotation_error / n_samples
    add = running_add / n_samples
    avg_cos_sim = running_cos_sim / n_samples  # 新增：平均余弦相似度
    avg_tran_error = running_translation_error/n_samples
    message = f'test Loss: {test_loss:.4f}, Mean Rotation Error: {mean_rotation_error:.4f}, ADD: {add:.4f}, Avg Cos Sim: {avg_cos_sim:.4f},Avg Tran Error:{avg_tran_error:.4f}'
    with open(os.path.join(args.saveroot, names, 'log.txt'), 'a') as f:
        f.write(message+'\n')
    print()
    print(message)


if __name__ == '__main__':
    seed_torch(seed=43)
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True, help='GPU ID to use (0-5)')
    parser.add_argument('mode', choices=['train', 'test'])
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--optim', type=str, default='adam')
    parser.add_argument('--lr_milestones', type=str, default=None)
    parser.add_argument('--num_warmup_steps', type=str, default=None)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--encoder_depth', type=int, default=6)
    parser.add_argument('--decoder_dim', type=int, default=512)
    parser.add_argument('--decoder_depth', type=int, default=6)
    parser.add_argument('--decoder_num_heads', type=int, default=6)
    parser.add_argument('--dim', type=int, default=384)
    parser.add_argument('--heads', type=int, required=True)
    parser.add_argument('--patch_size', type=int, required=True)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--n_epoch', type=int, required=True, default=1)
    parser.add_argument('--max_epoch', type=int, default=1)
    parser.add_argument('--dataroot', type=str, required=True)
    parser.add_argument('--n_classes', type=int)
    parser.add_argument('--saveroot', type=str, required=True)
    parser.add_argument('--paramroot', type=str, required=True)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_worker', type=int, default=8)
    parser.add_argument('--before_path', type=str, required=True)
    parser.add_argument('--after_path', type=str, required=True)
    parser.add_argument('--encoder_checkpoint', type=str, default='')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--mask_ratio', type=float, default=0.25)
    parser.add_argument('--channels', type=int, default=10)
    parser.add_argument('--point_num', type=int, default=512)
    parser.add_argument('--train_ratio', type=float, default=0.9)
    args = parser.parse_args()
    mode = args.mode
    args.name = args.name
    dataroot = args.dataroot
    paramroot = args.paramroot
  
    # ========== Dataset ==========
    augments = []
    test_dataset = FullTeethDataset(args, '/root/autodl-tmp/test.txt', False)
    test_data_loader = DataLoader(test_dataset, num_workers=args.n_worker, batch_size=1,
                                  shuffle=False, pin_memory=True)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = TADPM(args).to(device)
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # net = TADPM(args).to(device)
    # net = nn.DataParallel(net)
    if args.checkpoint != '':
        print('...loading...')
        checkpoint = torch.load(args.checkpoint)
        net.load_state_dict(checkpoint['model'], strict=True)
    print("Let's use", torch.cuda.device_count(), "GPUs!")

    # ========== Optimizer ==========
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.n_epoch)
    checkpoint_names = []
    checkpoint_path = os.path.join(args.saveroot, args.name)
    os.makedirs(checkpoint_path, exist_ok=True)

    #test.best_loss = 99999

    # ========== Start Testing ==========

    test(net, args.name, optimizer, scheduler, test_data_loader, args)
    print('test finished')