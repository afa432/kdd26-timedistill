#!/bin/bash
# usage: td_run.sh <pred_len> <extra args...>
P=$1; shift
S="--task_name long_term_forecast --is_training 1 --root_path ./dataset/ETT-small/ --data_path ETTh1.csv --model_id ETTh1_720_$P --model DMLP --data ETTh1 --features M --seq_len 720 --label_len 48 --pred_len $P --e_layers 2 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 --des Exp --itr 1 --learning_rate 0.01 --lradj type1 --d_model 512 --train_epochs 100 --norm non-stationary --num_workers 0"
TD_DEVICE=${TD_DEVICE:-mps} PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -u run.py $S "$@"
