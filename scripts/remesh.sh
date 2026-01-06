python data_preprocess/manifold.py \
    --dataroot '/root/autodl-tmp/output/before' \
    --manifold '/root/autodl-tmp/output/manifold' \
    --simplify '/root/autodl-tmp/output/simplify' 

# dataroot:The root to single tooth before treatment
# manifold: Output path for manifold

python data_preprocess/simplify.py \
    --dataroot '/root/autodl-tmp/output/before' \
    --manifold '/root/autodl-tmp/output/manifold' \
    --simplify '/root/autodl-tmp/output/simplify'

# simplify: Output path for simplify

python data_preprocess/datagen_maps.py \
    --dataroot '/root/autodl-tmp/output/simplify' \
    --output '/root/autodl-tmp/output/after_remesh' \

# dataroot：Ther root for single tooth after simplification
# output: Output root for data after remesh

