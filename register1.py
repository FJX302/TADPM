import torch
import os
import trimesh
import argparse

def register_rotation(index_list, dataroot1, dataroot2, outputroot):
    # 创建输出目录（如果不存在）
    os.makedirs(outputroot, exist_ok=True)

    # 循环遍历索引列表并调用注册旋转函数
    for index in index_list:
        print(f"Processing index: {index}")
        rot_matrix = torch.zeros(32, 3, 3).to(torch.float32)
        for i in range(32):
            obj_path1 = os.path.join(dataroot1, f'{index}_{i}.obj')
            obj_path2 = os.path.join(dataroot2, f'{index}_{i}.obj')
            if os.path.exists(obj_path1) and os.path.exists(obj_path2):
                mesh1 = trimesh.load_mesh(obj_path1)
                mesh2 = trimesh.load_mesh(obj_path2)
                mesh1.vertices = mesh1.vertices - mesh1.centroid
                mesh2.vertices = mesh2.vertices - mesh2.centroid
                matrix = trimesh.registration.icp(mesh1.vertices, mesh2.vertices, scale=False, max_iterations=50)[0]
                # matrix = trimesh.registration.icp(mesh1.vertices, mesh2, scale=False, max_iterations=50)[0]
                rot_matrix[i] = torch.from_numpy(matrix[:3, :3]).transpose(0, 1)
        torch.save(rot_matrix, os.path.join(outputroot, f'{index}.pkl'))

def main():
    parser = argparse.ArgumentParser(description="Register rotation matrices using ICP.")
    parser.add_argument("--dataroot1", type=str, help="Path to the first data root directory")
    parser.add_argument("--dataroot2", type=str, help="Path to the second data root directory")
    parser.add_argument("--outputroot", type=str, help="Path to the output root directory")
    parser.add_argument("--valid_file", type=str, help="Path to the output root directory")

    args = parser.parse_args()

    # 获取索引列表
      # 从 valid.txt 文件中读取索引列表
     # 从 valid.txt 文件中读取索引列表
    with open(args.valid_file, 'r') as f:
        index_list = [int(line.strip()) for line in f]
    # 调用 register_rotation 函数
    register_rotation(index_list, args.dataroot1, args.dataroot2, args.outputroot)

if __name__ == "__main__":
    main()