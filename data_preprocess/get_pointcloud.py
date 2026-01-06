import numpy as np
import open3d as o3d
from pathlib import Path
import os
import trimesh
import json
import numpy as np
from multiprocessing import Pool
import vedo
import torch
def farthest_point_sample(point, npoint):
        """
        Input:
            xyz: pointcloud data, [N, D]
            npoint: number of samples
        Return:
            centroids: sampled pointcloud index, [npoint, D]
        """
        N, D = point.shape
        xyz = point[:,:3]
        centroids = np.zeros((npoint,))
        distance = np.ones((N,)) * 1e10
        farthest = np.random.randint(0, N)
        for i in range(npoint):
            centroids[i] = farthest
            centroid = xyz[farthest, :]
            dist = np.sum((xyz - centroid) ** 2, -1)
            mask = dist < distance
            distance[mask] = dist[mask]
            farthest = np.argmax(distance, -1)
        point = point[centroids.astype(np.int32)]
        return point, centroids

def get_pointcloud(outputroot, obj, indexes):
    index = int(obj.name.split('_')[0])
    if index not in indexes:
        return
    point_num = 512
    mesh = trimesh.load_mesh(obj)
    points = farthest_point_sample(mesh.vertices, point_num)[0]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    new_name = obj.name.split('.')[0] + '.ply'
    o3d.io.write_point_cloud(os.path.join(outputroot, new_name), pcd)
    print(f"Saved {len(points)} points to {os.path.join(outputroot, new_name)}")

def get_pointcloud_with_center(outputroot, dataroot, obj, sample_num):
    try:
        new_name = obj.name.split('.')[0] + '.ply'
        output_path = os.path.join(outputroot, new_name)
        
        if not os.path.exists(output_path):
            point_num = sample_num
            mesh = trimesh.load_mesh(obj)
            points, centroids = farthest_point_sample(mesh.vertices, point_num)
            points = np.concatenate([points, np.array(mesh.centroid).reshape(1, -1)], axis=0)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            o3d.io.write_point_cloud(output_path, pcd)
            print(f"Saved {len(points)} points to {output_path}")
    except Exception as e:
        print(f"Error processing {obj.name}: {e}")

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--before_dataroot', type=str, required=True)
parser.add_argument('--after_dataroot', type=str, required=True)
parser.add_argument('--before_output', type=str, required=True)
parser.add_argument('--after_output', type=str, required=True)
parser.add_argument('--sample_num', type=int, default=512)
args = parser.parse_args()

before_dataroot = Path(args.before_dataroot)
after_dataroot = Path(args.after_dataroot)
before_output = args.before_output   #
after_output = args.after_output
os.makedirs(before_output,exist_ok=True)
os.makedirs(after_output,exist_ok=True)
pool = Pool(processes=32)
 # 处理 before_dataroot 中的文件
for obj in before_dataroot.iterdir():
    if not obj.is_file() or not obj.name.endswith('.obj'):
        continue
    print(f"Processing {obj.name} from before_dataroot")
    get_pointcloud_with_center(before_output, before_dataroot, obj, args.sample_num)

# 处理 after_dataroot 中的文件
for obj in after_dataroot.iterdir():
    if not obj.is_file() or not obj.name.endswith('.obj'):
        continue
    print(f"Processing {obj.name} from after_dataroot")
    get_pointcloud_with_center(after_output, after_dataroot, obj, args.sample_num)