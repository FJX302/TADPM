import json
import random
from pathlib import Path
import numpy as np
import os
import torch
import torch.utils.data as data
import trimesh
from scipy.spatial.transform import Rotation
import copy
import open3d as o3d
from torch.utils.data import Dataset
import numpy as np
from scipy.spatial.transform import Rotation as R
import openmesh as om
from sklearn.neighbors import KDTree

def randomize_mesh_orientation(mesh: trimesh.Trimesh):
    mesh1 = copy.deepcopy(mesh)
    axis_seq = ''.join(random.sample('xyz', 3))
    angles = [random.uniform(-30, 30) for _ in range(3)]
    rotation = Rotation.from_euler(axis_seq, angles, degrees=True)
    mesh1.vertices = rotation.apply(mesh1.vertices)
    return mesh1

def randomize_mesh_orientation2(mesh: trimesh.Trimesh):
    mesh1 = copy.deepcopy(mesh)
    axis_seq = ''.join(random.sample('xyz', 3))
    angles = [random.uniform(-30, 30) for _ in range(3)]
    rotation = Rotation.from_euler(axis_seq, angles, degrees=True)
    translation = np.array([random.uniform(-0.04, 0.04), random.uniform(-0.04, 0.04), random.uniform(-0.01, 0.01)])
    centroid = mesh.centroid
    mesh1.vertices = rotation.apply(mesh1.vertices - centroid) + centroid + translation
    return mesh1, rotation, translation

def read_pointcloud(path):
    pcd = o3d.io.read_point_cloud(path)
    xyz = np.asarray(pcd.points)
    return xyz

def random_scale(mesh: trimesh.Trimesh):
    mesh.vertices = mesh.vertices * np.random.normal(1, 0.1, size=(1, 3))
    return mesh

class TeethDataManager:
    def __init__(self, dataroot, train_ratio=0.3, augment=None):
        super().__init__()
        self.dataroot = Path(dataroot)
        self.augments = augment
        self.train_ratio = train_ratio
        self.feats = ['area', 'face_angles', 'curvs', 'normal']
        self.mesh_paths = []
        self.browse_dataroot()
    
    def browse_dataroot(self):
        for tooth in self.dataroot.iterdir():
            self.mesh_paths.append(tooth)
        
        random.shuffle(self.mesh_paths)
        split_point = int(len(self.mesh_paths) * self.train_ratio)
        self.train_objs = self.mesh_paths[:split_point]
        self.test_objs = self.mesh_paths[split_point:]
    
    def train_dataset(self):
        dataset = teethDataset(self.train_objs, True, self.augments)
        return dataset

    def test_dataset(self):
        dataset = teethDataset(self.test_objs, False, self.augments)
        return dataset

#处理单个牙齿数据
def load_mesh_shape(mesh, augments=[], request=[], seed=None,pointnum=512):
    for method in augments:
        if method == 'orient':
            mesh = randomize_mesh_orientation(mesh)
        if method == 'scale':
            mesh = random_scale(mesh)

    F = mesh.faces
    V = mesh.vertices

    Fs = mesh.faces.shape[0]
    face_coordinate = V[F.flatten()].reshape(-1, 9)

    face_center = V[F.flatten()].reshape(-1, 3, 3).mean(axis=1)
    vertex_normals = mesh.vertex_normals
    face_normals = mesh.face_normals
    face_curvs = np.vstack([
        (vertex_normals[F[:, 0]] * face_normals).sum(axis=1),
        (vertex_normals[F[:, 1]] * face_normals).sum(axis=1),
        (vertex_normals[F[:, 2]] * face_normals).sum(axis=1),
    ])

    feats = []
    if 'area' in request:
        feats.append(mesh.area_faces)
    if 'normal' in request:
        feats.append(face_normals.T)
    if 'center' in request:
        feats.append(face_center.T)
    if 'face_angles' in request:
        feats.append(np.sort(mesh.face_angles, axis=1).T)
    if 'curvs' in request:
        feats.append(np.sort(face_curvs, axis=0))

    feats = np.vstack(feats)
    patch_num = Fs // 4 // 4 // 4
    allindex = np.array(list(range(0, Fs)))
    indices = allindex.reshape(-1, patch_num).transpose(1, 0)

    feats_patch = feats[:, indices]
    center_patch = face_center[indices]
    cordinates_patch = face_coordinate[indices]
    faces_patch = mesh.faces[indices]

    feats_patch = feats_patch
    center_patch = center_patch
    cordinates_patch = cordinates_patch
    faces_patch = faces_patch

    feats_patcha = np.concatenate((feats_patch, np.zeros((10, 256 - patch_num, 64), dtype=np.float32)), 1)
    center_patcha = np.concatenate((center_patch, np.zeros((256 - patch_num, 64, 3), dtype=np.float32)), 0)
    cordinates_patcha = np.concatenate((cordinates_patch, np.zeros((256 - patch_num, 64, 9), dtype=np.float32)), 0)
    faces_patcha = np.concatenate((faces_patch, np.zeros((256 - patch_num, 64, 3), dtype=int)), 0)
    Fs_patcha = np.array(Fs)
  
   # 生成螺旋邻接矩阵
    spiral_adj = extract_spirals(mesh, seq_length=9, dilation=2)

    # 将 spiral_adj 分成 256 个块，每个块有 128 个点
    points_per_patch = 129
    patches = []

    for i in range(0, len(spiral_adj), points_per_patch):
        patch = spiral_adj[i:i + points_per_patch]
        if len(patch) < points_per_patch:
            # 如果最后一块不足 128 个点，则填充零
            padding = np.zeros((points_per_patch - len(patch), 9), dtype=np.int64)
            patch = np.concatenate((patch, padding), axis=0)
        patches.append(patch)

    # 确保我们有 256 个块
    if len(patches) < 256:
        # 如果总块数少于 256，则填充空块
        empty_patch = np.zeros((points_per_patch, 9), dtype=np.int64)
        for _ in range(256 - len(patches)):
            patches.append(empty_patch)

    spiral_adj_patches = np.stack(patches[:256])  # 只取前 256 个块

    print('center_patcha', center_patcha.shape)
    print('spiral_adj_patches', spiral_adj_patches.shape)

    return feats_patcha, center_patcha, cordinates_patcha, faces_patcha, Fs_patcha, spiral_adj_patches
 

class teethDataset(data.Dataset):
    def __init__(self, objs, train=True, augment=None):
        super().__init__()

        self.augments = []
        self.feats = ['area', 'face_angles', 'curvs', 'normal']
        self.mesh_paths = objs

        if train and augment:
            self.augments = augment
    
    def __len__(self):
        return len(self.mesh_paths)
    
    def __getitem__(self, idx):
        label = 0
        mesh = trimesh.load_mesh(self.mesh_paths[idx])
        feats, center, cordinates, faces, Fs, spiral_adj = load_mesh_shape(mesh, augments=self.augments, request=self.feats,pointnum=512)

        return feats, center, cordinates, faces, Fs, label, str(self.mesh_paths[idx]), spiral_adj
 
    
def _next_ring(mesh, last_ring, visited):
    res = []

    def is_new_vertex(idx):
        return (idx not in last_ring and idx not in visited and idx not in res)

    for vh1_idx in last_ring:
        after_last_ring = False
        for vh2_idx in mesh.vertex_neighbors[vh1_idx]:  # 直接访问 vertex_neighbors 列表
            if after_last_ring:
                if is_new_vertex(vh2_idx):
                    res.append(vh2_idx)
            if vh2_idx in last_ring:
                after_last_ring = True
        for vh2_idx in mesh.vertex_neighbors[vh1_idx]:  # 再次访问 vertex_neighbors 列表
            if vh2_idx in last_ring:
                break
            if is_new_vertex(vh2_idx):
                res.append(vh2_idx)
    return res
#提取螺旋索引
def extract_spirals(mesh, seq_length, dilation=1):
    spirals = []
    
    for vh0_idx in range(len(mesh.vertices)):
        visited = set([vh0_idx])
        spiral = [vh0_idx]
        
        # 获取第一环顶点
        one_ring = mesh.vertex_neighbors[vh0_idx]
        spiral.extend(one_ring)
        visited.update(one_ring)
        
        last_ring = one_ring
        while len(spiral) < seq_length * dilation:
            next_ring = _next_ring(mesh, last_ring, visited)
            if not next_ring:
                break
            spiral.extend(next_ring)
            visited.update(next_ring)
            last_ring = next_ring
        
        # 如果螺旋序列不够长，使用 KDTree 补充剩余部分
        if len(spiral) < seq_length * dilation:
            remaining = seq_length * dilation - len(spiral)
            kdt = KDTree(mesh.vertices, metric='euclidean')
            current_point = mesh.vertices[spiral[-1]]
            _, nearest_indices = kdt.query(current_point, k=remaining + len(visited))
            nearest_indices = [idx for idx in nearest_indices if idx not in visited][:remaining]
            spiral.extend(nearest_indices)
        
        # 根据膨胀系数采样
        spirals.append(spiral[:seq_length * dilation][::dilation])
    
    # 将螺旋序列转换为二维数组
    spirals = np.array(spirals, dtype=np.int64)
    return spirals
class TeethDataset:
    def __init__(self, dataroot, before_path, after_path, paramroot, indexes, feats, train=False, point_num=512):
        self.dataroot = dataroot
        self.before_path = before_path
        self.after_path = after_path
        self.paramroot = paramroot
        self.indexes = indexes
        self.feats = feats
        self.train = train
        self.point_num = point_num

    def __getitem__(self, idx):
        point_num = self.point_num
        feats = np.zeros((32, 10, 256, 64))
        center = np.zeros((32, 256, 64, 3))
        cordinates = np.zeros((32, 256, 64, 9))
        faces = np.zeros((32, 256, 64, 3))
        spiral_adj = []  # 存储螺旋索引
        Fs = np.zeros(32)
        before_points = np.zeros((32, point_num, 3))
        after_points = np.zeros((32, point_num, 3))
        centroid = np.zeros((32, 3))
        after_centroid = np.zeros((32, 3))
        quaternion = np.zeros((32, 4))
        index = self.indexes[idx]
        masks = np.zeros((32), dtype=np.int32)

        if self.train:
            rotation_matrix = torch.load(os.path.join(self.paramroot, f'{index}.pkl'))  # gt rotation matrix

        for i in range(1, 31):
            obj_path = os.path.join(self.dataroot, f'{index}_{i}.obj')
            before_path = os.path.join(self.before_path, f'{index}_{i}.ply')
            after_path = os.path.join(self.after_path, f'{index}_{i}.ply')

            if os.path.exists(obj_path) and os.path.exists(before_path) and os.path.exists(after_path):
                mesh = trimesh.load_mesh(obj_path, process=False)
                masks[i] = 1
                before = read_pointcloud(before_path)
                before_points[i] = before[:point_num]
                centroid[i] = before[point_num]
                after = read_pointcloud(after_path)
                after_points[i] = after[:point_num]
                after_centroid[i] = after[point_num]

                if self.train and np.random.rand() < 0.3:
                    mesh, rotation, translation = randomize_mesh_orientation2(mesh)
                    before_points[i] = rotation.apply(before_points[i] - np.expand_dims(centroid[i], 0)) + np.expand_dims(centroid[i] + translation, 0)
                    centroid[i] = centroid[i] + translation
                    rotation_matrix[i] = np.matmul(rotation.as_matrix(), rotation_matrix[i])

                feats_i, center_i, cordinates_i, faces_i, Fs_i, spiral_adj_i = load_mesh_shape(mesh, request=self.feats, pointnum=point_num)
                feats[i] = feats_i
                center[i] = center_i
                cordinates[i] = cordinates_i
                faces[i] = faces_i
                Fs[i] = Fs_i
                
                # 确保 spiral_adj_i 是 (256, 128, 9) 的形状
                if spiral_adj_i.shape != (256, 128, 9):
                    # 如果不匹配，则进行调整
                    if spiral_adj_i.shape[0] > 256:
                        spiral_adj_i = spiral_adj_i[:256]
                    else:
                        padding = np.zeros((256 - spiral_adj_i.shape[0], 128, 9), dtype=spiral_adj_i.dtype)
                        spiral_adj_i = np.concatenate([spiral_adj_i, padding], axis=0)

                    if spiral_adj_i.shape[1] > 128:
                        spiral_adj_i = spiral_adj_i[:, :128]
                    else:
                        padding = np.zeros((256, 128 - spiral_adj_i.shape[1], 9), dtype=spiral_adj_i.dtype)
                        spiral_adj_i = np.concatenate([spiral_adj_i, padding], axis=1)

                spiral_adj.append(spiral_adj_i)

                obb = mesh.bounding_box_oriented
                rotation = copy.copy(obb.primitive.transform[:3, :3])
                rotation = R.from_matrix(rotation)
                quaternion[i] = rotation.as_quat()

        # 确保 spiral_adj 列表中有 32 个元素
        while len(spiral_adj) < 32:
            # 对于无效的 mesh，使用零填充的张量
            zero_spiral_adj = np.zeros((256, 128, 9), dtype=np.float32)
            spiral_adj.append(zero_spiral_adj)

        # 将填充后的螺旋索引转换为张量
        spiral_adj_tensor = torch.tensor(np.stack(spiral_adj), dtype=torch.long)

        print('center', center.shape)
        if self.train:
            rotation_matrix = rotation_matrix.reshape(32, 9)[:, :6]
            gt_params = torch.cat([torch.from_numpy(after_centroid.copy()), rotation_matrix], dim=-1)
            return feats, center, cordinates, faces, Fs, index, before_points, after_points, centroid, after_centroid, gt_params, masks, quaternion, spiral_adj_tensor
        else:
            return feats, center, cordinates, faces, Fs, index, before_points, after_points, centroid, after_centroid, masks, quaternion, spiral_adj_tensor

    def __len__(self):
        return len(self.indexes)