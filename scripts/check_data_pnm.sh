# nohup bash scripts/check_data_pnm.sh > logs/check_pnm.log 2>&1 &

python -u scripts/check_pnm_npz.py data/PartNetMobility/train_4K --expected-count 4000 --expected-source PartNetMobility/train
python -u scripts/check_pnm_npz.py data/PartNetMobility/val_200 --expected-count 200 --expected-source PartNetMobility/val
python -u scripts/check_pnm_npz.py data/PartNetMobility/test_standard --expected-count 0 --expected-source PartNetMobility/test
