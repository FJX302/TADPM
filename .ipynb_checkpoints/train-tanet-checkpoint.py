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
from models.tanet import TANet
from models.util import progress_bar
torch.cuda.empty_cache()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'

def seed_torch(seed=12):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def get_matrix(centroid):
    return torch.cdist(centroid, centroid)

def get_matrix_mask(masks):
    f_masks = masks.float()
    matrix_mask = torch.bmm(f_masks.unsqueeze(-1), f_masks.unsqueeze(-2))
    return matrix_mask
def load_checkpoint(net, optimizer, scheduler, checkpoint_path):
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path)
        net.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1  # 从下一个epoch开始
        print(f"Checkpoint loaded. Resuming training from epoch {start_epoch}.")
        return start_epoch
    else:
        print("No checkpoint provided or checkpoint not found. Starting training from scratch.")
        return 0
    
def train(net, optimizer, names, scheduler, train_dataset, epoch, args):
    net.train()
    running_loss = 0
    n_samples = 0

    for it, (feats_patch, center_patch, coordinate_patch, face_patch, np_Fs, index, before_points, after_points, centroid, after_centroid, gt_params, masks, quaterion) in enumerate(train_dataset):
        optimizer.zero_grad()

        # Move data to GPU
        faces = face_patch.to(torch.float32).cuda()
        feats = feats_patch.to(torch.float32).cuda()
        centers = center_patch.to(torch.float32).cuda()
        gt_params = gt_params.to(torch.float32).cuda()
        Fs = np_Fs.cuda()
        coordinates = coordinate_patch.cuda()
        centroid = centroid.to(torch.float32).cuda()
        after_centroid = after_centroid.to(torch.float32).cuda()
        masks = masks.cuda()
        before_points = before_points.to(torch.float32).cuda()
        after_points = after_points.to(torch.float32).cuda()
        outputs = net(faces, centroid, before_points)  # Adjusted to match TANet's forward method

        # Separate the output into predicted centroid and DOFs
        predicted_centroid = outputs[:, :, :3]
        dofs = rearrange(outputs[:, :, 3:], 'b n c -> (b n) c')

        # Loss calculation
        criterion = nn.MSELoss(reduction='none')
        rot_matrix = rotation_6d_to_matrix(dofs)
        predicted_points = rearrange(before_points - centroid.unsqueeze(2), 'b n p c -> (b n) p c')
        predicted_points = torch.bmm(predicted_points, rot_matrix)
        predicted_points = predicted_points + rearrange(predicted_centroid, 'b n c -> (b n) c').unsqueeze(1)
        after_points = rearrange(after_points, 'b n p c -> (b n) p c')

        # Chamfer distance loss for point cloud alignment
        loss1 = criterion(predicted_points, after_points).sum(dim=(1, 2))
        loss1 = 0.001 * (loss1 * masks.flatten()).sum()

        # Loss for parameter regression
        loss2 = 0.03 * ((criterion(outputs, gt_params).sum(dim=-1)) * masks).sum()

        # Position loss for centroid prediction
        loss3 = 0.1 * (criterion(get_matrix(centroid), get_matrix(predicted_centroid)) * get_matrix_mask(masks)).sum()

        # Total loss
        loss = loss1 + loss2 + loss3

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        # Update running loss
        running_loss += loss.item() * faces.size(0)
        n_samples += faces.size(0)

        # Progress bar update
        progress_bar(it, len(train_dataset), 'Train Loss: %.3f' % (running_loss / n_samples))

    # Step the scheduler
    scheduler.step()

    # Calculate epoch loss
    epoch_loss = running_loss / n_samples
    message = 'epoch ({:}): {:} Train Loss: {:.4f}'.format(names, epoch, epoch_loss)
    with open(os.path.join(args.saveroot, names, 'log.txt'), 'a') as f:
        f.write(message + '\n')
    print()
    print(message)

    # Save model checkpoint every 50 epochs
    if (epoch + 1) % 50 == 0:
        if (epoch + 1) >= 300:
            checkpoint_path = os.path.join(args.saveroot, names, f'acc-{epoch_loss:.4f}-{epoch}.pkl')
            torch.save({
                'model': net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch
            }, checkpoint_path)
            print(f"Model checkpoint saved at {checkpoint_path}")

if __name__ == '__main__':
    # Set random seed for reproducibility
    seed_torch(seed=43)

    # Parse command-line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True, help='GPU ID to use (0-5)')
    parser.add_argument('mode', choices=['train', 'test'])
    parser.add_argument('--name', type=str, required=True)
    parser.add_argument('--optim', type=str, default='adam')
    parser.add_argument('--lr_milestones', type=str, default=None)
    parser.add_argument('--num_warmup_steps', type=int, default=None)
    parser.add_argument('--depth', type=int, required=True)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--encoder_depth', type=int, default=6)
    parser.add_argument('--decoder_dim', type=int, default=512)
    parser.add_argument('--decoder_depth', type=int, default=6)
    parser.add_argument('--decoder_num_heads', type=int, default=6)
    parser.add_argument('--dim', type=int, default=384)
    parser.add_argument('--heads', type=int, required=True)
    parser.add_argument('--patch_size', type=int, required=True)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--n_epoch', type=int, required=True, default=200)
    parser.add_argument('--max_epoch', type=int, default=500)
    parser.add_argument('--dataroot', type=str, required=True)
    parser.add_argument('--n_classes', type=int)
    parser.add_argument('--saveroot', type=str, required=True)
    parser.add_argument('--paramroot', type=str, required=True)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_worker', type=int, default=8)
    parser.add_argument('--before_path', type=str, required=True)
    parser.add_argument('--after_path', type=str, required=True)
    parser.add_argument('--mask_ratio', type=float, default=0.25)
    parser.add_argument('--channels', type=int, default=10)
    parser.add_argument('--point_num', type=int, default=512)
    parser.add_argument('--train_ratio', type=float, default=0.9)
    parser.add_argument('--checkpoint', type=str, default='', help='/root/autodl-tmp/outputtanet/acc-1.7540-199.pkl')
    args = parser.parse_args()

    # Initialize the TANet model
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = TANet(args).to(device)
    #net = nn.DataParallel(net)

    # Initialize the optimizer
    optimizer = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Initialize the learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.n_epoch)

    # Create checkpoint directory
    checkpoint_path = os.path.join(args.saveroot, args.name)
    os.makedirs(checkpoint_path, exist_ok=True)

    # Load the dataset
    train_dataset = FullTeethDataset(args, '/root/autodl-tmp/train1.txt', True)
    train_data_loader = data.DataLoader(train_dataset, num_workers=args.n_worker, batch_size=2,
                                        shuffle=True, pin_memory=True, drop_last=True)

    # Load checkpoint if provided
    start_epoch = load_checkpoint(net, optimizer, scheduler, args.checkpoint)

    # Start training from the saved epoch
    for epoch in range(start_epoch, start_epoch + 300):  # 继续训练300轮
        print(f'Epoch {epoch}')
        if epoch >= args.max_epoch:
            print(f"Stopping training at epoch {epoch} due to max_epoch limit.")
            break
        train(net, optimizer, args.name, scheduler, train_data_loader, epoch, args)
        print(f'Training finished for epoch {epoch}')