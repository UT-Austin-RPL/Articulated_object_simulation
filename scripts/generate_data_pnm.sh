# before running this script, you should fix src/s2u/utils/libmesh/inside_mesh.py
# then:
# pip install -e .
# python scripts/convonet_setup.py build_ext --inplace

python scripts/generate_data_seg.py --object-set PartNetMobility/train data/PartNetMobility/train_4K --num-scenes 4000 --pos-rot 0 --global-scaling 0.8 --num-proc 50 --sample-method mix --dense-photo > logs/pybullet_warnings.log
python scripts/generate_data_seg.py --object-set PartNetMobility/val data/PartNetMobility/val_200 --num-scenes 200 --pos-rot 0 --global-scaling 0.8 --num-proc 25 --sample-method uniform --dense-photo --canonical > logs/pybullet_warnings.log
python scripts/generate_data_seg_test.py --object-set PartNetMobility/test data/PartNetMobility/test_standard --pos-rot 0 --global-scaling 0.8 --dense-photo > logs/pybullet_warnings.log
