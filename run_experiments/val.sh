#!/bin/bash
# python ftir_ML.py --train_csv ./../data/03Nov2025/spectra_raw.csv --model plsr --preprocess snv scale --save_model bundle.joblib --wn_start 2500 --wn_end 3000 --eval_on train

val_csv="./../data/26Nov2025/blind/spectra_raw.csv"

# plsr
model="plsr"
load_model="./runs/plsr_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model

# pcr
model="pcr"
load_model="./runs/pcr_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model

# "svr"
model="svr"
load_model="./runs/svr_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model

# , "ridge", "
model="ridge"
load_model="./runs/ridge_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model

# lasso", 
model="lasso"
load_model="./runs/lasso_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model

# "rf",
model="rf"
load_model="./runs/rf_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model


#  "gbrt"]
model="gbrt"
load_model="./runs/gbrt_snv_scale_2500_3000_raw/bundle.joblib"
python ftir_ML.py --val_csv "$val_csv" --model $model --predict --load_model $load_model
