# nohup bash scripts/check_data_s2m.sh > logs/check_s2m.log 2>&1 &

python -u scripts/check_s2m_npz.py data/Shape2Motion/faucet_train_1K --expected-count 1000 --expected-source Shape2Motion/faucet/train
python -u scripts/check_s2m_npz.py data/Shape2Motion/faucet_val_50 --expected-count 50 --expected-source Shape2Motion/faucet/val
python -u scripts/check_s2m_npz.py data/Shape2Motion/faucet_test_standard --expected-count 0 --expected-source Shape2Motion/faucet/test

python -u scripts/check_s2m_npz.py data/Shape2Motion/oven_train_1K --expected-count 1000 --expected-source Shape2Motion/oven/train
python -u scripts/check_s2m_npz.py data/Shape2Motion/oven_val_50 --expected-count 50 --expected-source Shape2Motion/oven/val
python -u scripts/check_s2m_npz.py data/Shape2Motion/oven_test_standard --expected-count 0 --expected-source Shape2Motion/oven/test

python -u scripts/check_s2m_npz.py data/Shape2Motion/laptop_train_1K --expected-count 1000 --expected-source Shape2Motion/laptop/train
python -u scripts/check_s2m_npz.py data/Shape2Motion/laptop_val_50 --expected-count 50 --expected-source Shape2Motion/laptop/val
python -u scripts/check_s2m_npz.py data/Shape2Motion/laptop_test_standard --expected-count 0 --expected-source Shape2Motion/laptop/test

python -u scripts/check_s2m_npz.py data/Shape2Motion/cabinet_train_1K --expected-count 1000 --expected-source Shape2Motion/cabinet/train
python -u scripts/check_s2m_npz.py data/Shape2Motion/cabinet_val_50 --expected-count 50 --expected-source Shape2Motion/cabinet/val
python -u scripts/check_s2m_npz.py data/Shape2Motion/cabinet_test_standard --expected-count 0 --expected-source Shape2Motion/cabinet/test