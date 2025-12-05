#!/bin/bash
# python ftir_ML.py --train_csv ./../data/03Nov2025/spectra_raw.csv --model plsr --preprocess snv scale --save_model bundle.joblib --wn_start 2500 --wn_end 3000 --eval_on train

train_csv="./../data/03Nov2025/spectra_raw.csv"
preprocess="snv scale"
save_model="bundle.joblib"
eval_on="train"
wn_start=2500
wn_end=3000

# plsr
model="plsr"
exp_name="plsr_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name

# pcr
model="pcr"
exp_name="pcr_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name

# "svr"
model="svr"
exp_name="svr_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name

# , "ridge", "
model="ridge"
exp_name="ridge_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name

# lasso", 
model="lasso"
exp_name="lasso_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name

# "rf",
model="rf"
exp_name="rf_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name


#  "gbrt"]
model="gbrt"
exp_name="gbrt_snv_scale_2500_3000_raw"
python ftir_ML.py --train_csv "$train_csv" --model $model --preprocess $preprocess --save_model $save_model --wn_start $wn_start --wn_end $wn_end --eval_on $eval_on --exp_name $exp_name
