# Automatic tooth alignment method based on dual-branch feature fusion

This is the PyTorch implementation of our Method.

### Requirements

To install python requirements:

```shell
pip install -r requirements.txt
```

To install chamfer distance:

```shell
cd chamfer_dist
python setup.py install
```

To install manifold, please refer to https://github.com/ZhaoHengJiang/MeshReconstruction/tree/main/Manifold

### Data pre-process

- To get single tooth mesh files:

```shell
bash scripts/get_mesh.sh
```

- To get pointcloud files:

```shell
bash scripts/get_pointcloud.sh
```

- To get remesh files:

```shell
bash scripts/remesh.sh
```

### Pretrain

- To pretrain ETMAE:

```shell
bash scripts/pretrain1.sh
```

You can also refer to https://github.com/liang3588/MeshMAE

### Train

- To train the our method model:

```shell
bash scripts/train_end.sh
```

When training model, you should set the path to pretrained ETMAE model checkpoint.

### Test

- To visualize method's results, run:

```
bash scripts/get_result_end.sh
```
