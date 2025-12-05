import math
import os
import tempfile
import warnings
import pandas as pd
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import Trainer, TrainingArguments, set_seed

from tsfm_public import TimeSeriesPreprocessor, get_datasets
from tsfm_public.toolkit.get_model import get_model
from tsfm_public.toolkit.lr_finder import optimal_lr_finder
from tsfm_public.toolkit.visualization import plot_predictions

warnings.filterwarnings("ignore")

SEED = 42
set_seed(SEED)

TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r2"
CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 96
OUT_DIR = "ttm_finetuned_models/"
os.makedirs(OUT_DIR, exist_ok=True)

# ------------------------------ Load DBS Dataset ------------------------------
custom_data_path = "small cleaned DBS.csv"
timestamp_column = "Date"

# SAFE DATE PARSING (dd/mm/yyyy)
data_custom = pd.read_csv(custom_data_path, parse_dates=[timestamp_column], dayfirst=True)

# Choose correct target columns
target_columns = ['Price', 'Open', 'High', 'Low', 'vol_clean']

id_columns = []
column_specifiers_custom = {
    "timestamp_column": timestamp_column,
    "id_columns": id_columns,
    "target_columns": target_columns,
    "control_columns": []  # you can add controls later if needed
}

# Create split indexes
n = len(data_custom)
split_config_custom = {
    "train": [0, int(n * 0.7)],
    "valid": [int(n * 0.7), int(n * 0.85)],
    "test": [int(n * 0.85), n]
}

# ------------------------------ Helper ------------------------------
def predictions_to_df(preds, target_name):
    df = pd.DataFrame(preds)
    df.columns = [f"{target_name}_t+{i+1}" for i in range(preds.shape[1])]
    return df


# ------------------------------ Zero-shot evaluation ------------------------------
def zeroshot_eval(data, column_specifiers, split_config, dataset_name,
                  batch_size, context_length=512, forecast_length=96):

    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=forecast_length,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard"
    )

    model = get_model(
        TTM_MODEL_PATH,
        context_length=context_length,
        prediction_length=forecast_length,
        freq_prefix_tuning=False,
        prefer_l1_loss=False,
        prefer_longer_context=True,
    )

    dset_train, dset_val, dset_test = get_datasets(
        tsp, data, split_config, use_frequency_token=model.config.resolution_prefix_tuning
    )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=tempfile.mkdtemp(),
            per_device_eval_batch_size=batch_size,
            report_to="none",
            seed=SEED
        )
    )

    print("\n" + "+"*20, "Zero-shot Test MSE", "+"*20)
    print(trainer.evaluate(dset_test))

    predictions_dict = trainer.predict(dset_test)
    preds = predictions_dict.predictions[0]

    print("preds shape:", getattr(preds, 'shape', None))

    # Handle prediction shape
    if preds.ndim != 3:
        raise ValueError("Expected prediction shape (samples, pred_len, channels).")

    # Plot for each target
    for i, target_col in enumerate(column_specifiers["target_columns"]):
        channel_preds = preds[:, :, i]

        pred_df = predictions_to_df(channel_preds, target_col)

        plot_predictions(
            input_df=data.iloc[split_config["test"][0]:split_config["test"][1]],
            predictions_df=pred_df,
            timestamp_column=column_specifiers["timestamp_column"],
            freq="d",
            plot_dir=os.path.join(OUT_DIR, dataset_name),
            plot_prefix=f"zeroshot_{target_col}"
        )

    print("Zero-shot forecasting complete.\n")


# ------------------------------ Few-shot fine-tuning ------------------------------
def fewshot_finetune_eval(data, column_specifiers, split_config, dataset_name,
                          batch_size, learning_rate=None,
                          context_length=CONTEXT_LENGTH,
                          forecast_length=PREDICTION_LENGTH,
                          fewshot_percent=5, freeze_backbone=True,
                          num_epochs=50, save_dir=OUT_DIR,
                          loss="mse", quantile=0.5):

    out_dir = os.path.join(save_dir, dataset_name)
    os.makedirs(out_dir, exist_ok=True)
    print("-" * 20, f"Few-shot {fewshot_percent}%", "-" * 20)

    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=forecast_length,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard"
    )

    model = get_model(
        TTM_MODEL_PATH,
        context_length=context_length,
        prediction_length=forecast_length,
        prefer_l1_loss=False,
        prefer_longer_context=True,
        loss=loss,
        quantile=quantile
    )

    dset_train, dset_val, dset_test = get_datasets(
        tsp, data, split_config,
        fewshot_fraction=fewshot_percent / 100,
        fewshot_location="first",
        use_frequency_token=model.config.resolution_prefix_tuning,
    )

    # Freeze backbone if desired
    if freeze_backbone:
        for param in model.backbone.parameters():
            param.requires_grad = False

    # Auto find LR if not provided
    if learning_rate is None:
        learning_rate, model = optimal_lr_finder(model, dset_train, batch_size=batch_size)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=os.path.join(out_dir, "output"),
            overwrite_output_dir=True,
            learning_rate=learning_rate,
            num_train_epochs=num_epochs,
            do_eval=True,
            eval_strategy="epoch",
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            dataloader_num_workers=4,
            report_to="none",
            save_strategy="epoch",
            logging_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            seed=SEED,
        ),
        train_dataset=dset_train,
        eval_dataset=dset_val,
    )

    trainer.train()

    print("\n" + "+"*20, f"Few-shot Test MSE {fewshot_percent}%", "+"*20)
    print(trainer.evaluate(dset_test))

    preds = trainer.predict(dset_test).predictions[0]

    # Plot per target column
    for i, target_col in enumerate(column_specifiers["target_columns"]):
        channel_preds = preds[:, :, i]

        pred_df = predictions_to_df(channel_preds, target_col)

        plot_predictions(
            input_df=data.iloc[split_config["test"][0]:split_config["test"][1]],
            predictions_df=pred_df,
            timestamp_column=column_specifiers["timestamp_column"],
            freq="d",
            plot_dir=os.path.join(out_dir),
            plot_prefix=f"fewshot_{target_col}"
        )

    print("Few-shot fine-tuning complete.\n")


# ------------------------------ MAIN ------------------------------
if __name__ == "__main__":
    DATASET_NAME = "DBS"

    # Zero-shot evaluation
    zeroshot_eval(
        data=data_custom,
        column_specifiers=column_specifiers_custom,
        split_config=split_config_custom,
        dataset_name=DATASET_NAME,
        batch_size=64,
        context_length=CONTEXT_LENGTH,
        forecast_length=PREDICTION_LENGTH
    )

    # Few-shot evaluation (5%)
    fewshot_finetune_eval(
        data=data_custom,
        column_specifiers=column_specifiers_custom,
        split_config=split_config_custom,
        dataset_name=DATASET_NAME,
        batch_size=64,
        fewshot_percent=5,
        learning_rate=0.001,
        context_length=CONTEXT_LENGTH,
        forecast_length=PREDICTION_LENGTH,
        num_epochs=50,
        freeze_backbone=True,
        save_dir=OUT_DIR
    )
