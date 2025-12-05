import math
import os
import tempfile
import warnings
import pandas as pd
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, set_seed
from transformers.integrations import INTEGRATION_TO_CALLBACK

# granite-tsfm imports
from tsfm_public import TimeSeriesPreprocessor, TrackingCallback, count_parameters, get_datasets
from tsfm_public.toolkit.get_model import get_model
from tsfm_public.toolkit.lr_finder import optimal_lr_finder
from tsfm_public.toolkit.visualization import plot_predictions

# Suppress warnings
warnings.filterwarnings("ignore")

# Seed for reproducibility
SEED = 42
set_seed(SEED)

# TTM model choice
TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r2"
CONTEXT_LENGTH = 512
PREDICTION_LENGTH = 96

# Output folder
OUT_DIR = "ttm_finetuned_models/"

# ------------------------------
# Example 1: Custom CSV dataset
# ------------------------------
custom_data_path = "small cleaned DBS.csv"
timestamp_column = "Date"
id_columns = []
target_columns = ['Price', 'Open', 'High', 'Low', 'Vol.', 'vol_clean']

data_custom = pd.read_csv(custom_data_path, parse_dates=[timestamp_column])
n = len(data_custom)
split_config_custom = {
    "train": [0, int(n*0.7)],
    "valid": [int(n*0.7), int(n*0.85)],
    "test": [int(n*0.85), n],
}

column_specifiers_custom = {
    "timestamp_column": timestamp_column,
    "id_columns": id_columns,
    "target_columns": target_columns,
    "control_columns": [],
}

print("Custom dataset loaded:", data_custom.shape)
print("Split configuration:", split_config_custom)
print("Columns:", target_columns)

# ------------------------------
# Example 2: ETTh1 dataset
# ------------------------------
TARGET_DATASET = "etth1"
dataset_path = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
timestamp_column_etth = "date"
id_columns_etth = []
target_columns_etth = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
split_config_etth = {
    "train": [0, 8640],
    "valid": [8640, 11520],
    "test": [11520, 14400],
}

data_etth = pd.read_csv(dataset_path, parse_dates=[timestamp_column_etth])

column_specifiers_etth = {
    "timestamp_column": timestamp_column_etth,
    "id_columns": id_columns_etth,
    "target_columns": target_columns_etth,
    "control_columns": [],
}

# ------------------------------
# Zero-shot evaluation
# ------------------------------
def zeroshot_eval(data, column_specifiers, split_config, dataset_name, batch_size, context_length=512, forecast_length=96):
    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=forecast_length,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard",
    )

    model = get_model(
        TTM_MODEL_PATH,
        context_length=context_length,
        prediction_length=forecast_length,
        freq_prefix_tuning=False,
        freq=None,
        prefer_l1_loss=False,
        prefer_longer_context=True,
    )

    dset_train, dset_val, dset_test = get_datasets(
        tsp, data, split_config, use_frequency_token=model.config.resolution_prefix_tuning
    )

    temp_dir = tempfile.mkdtemp()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=temp_dir,
            per_device_eval_batch_size=batch_size,
            seed=SEED,
            report_to="none",
        ),
    )

    print("+" * 20, "Test MSE zero-shot", "+" * 20)
    zeroshot_output = trainer.evaluate(dset_test)
    print(zeroshot_output)

    predictions_dict = trainer.predict(dset_test)
    print(predictions_dict.predictions[0].shape)
    print(predictions_dict.predictions[1].shape)

    plot_predictions(
        model=trainer.model,
        dset=dset_test,
        plot_dir=os.path.join(OUT_DIR, dataset_name),
        plot_prefix="test_zeroshot",
        indices=[685, 118, 902, 1984, 894, 967, 304, 57, 265, 1015],
        channel=0,
    )

# ------------------------------
# Few-shot fine-tuning & evaluation
# ------------------------------
def fewshot_finetune_eval(
    data,
    column_specifiers,
    split_config,
    dataset_name,
    batch_size,
    learning_rate=None,
    context_length=CONTEXT_LENGTH,
    forecast_length=PREDICTION_LENGTH,
    fewshot_percent=5,
    freeze_backbone=True,
    num_epochs=50,
    save_dir=OUT_DIR,
    loss="mse",
    quantile=0.5,
):
    out_dir = os.path.join(save_dir, dataset_name)
    print("-" * 20, f"Running few-shot {fewshot_percent}%", "-" * 20)

    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=forecast_length,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard",
    )

    if "ett" in dataset_name:
        model = get_model(
            TTM_MODEL_PATH,
            context_length=context_length,
            prediction_length=forecast_length,
            freq_prefix_tuning=False,
            freq=None,
            prefer_l1_loss=False,
            prefer_longer_context=True,
            head_dropout=0.7,
            loss=loss,
            quantile=quantile,
        )
    else:
        model = get_model(
            TTM_MODEL_PATH,
            context_length=context_length,
            prediction_length=forecast_length,
            freq_prefix_tuning=False,
            freq=None,
            prefer_l1_loss=False,
            prefer_longer_context=True,
            loss=loss,
            quantile=quantile,
        )

    dset_train, dset_val, dset_test = get_datasets(
        tsp,
        data,
        split_config,
        fewshot_fraction=fewshot_percent / 100,
        fewshot_location="first",
        use_frequency_token=model.config.resolution_prefix_tuning,
    )

    if freeze_backbone:
        print("Number of params before freezing backbone", count_parameters(model))
        for param in model.backbone.parameters():
            param.requires_grad = False
        print("Number of params after freezing the backbone", count_parameters(model))

    if learning_rate is None:
        learning_rate, model = optimal_lr_finder(model, dset_train, batch_size=batch_size)
        print("OPTIMAL SUGGESTED LEARNING RATE =", learning_rate)

    print(f"Using learning rate = {learning_rate}")
    training_args = TrainingArguments(
        output_dir=os.path.join(out_dir, "output"),
        overwrite_output_dir=True,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        do_eval=True,
        eval_strategy="epoch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        dataloader_num_workers=8,
        report_to="none",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        logging_dir=os.path.join(out_dir, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
    )

    early_stopping_callback = EarlyStoppingCallback(
        early_stopping_patience=10,
        early_stopping_threshold=1e-5,
    )
    tracking_callback = TrackingCallback()

    optimizer = AdamW(model.parameters(), lr=learning_rate)
    scheduler = OneCycleLR(
        optimizer,
        learning_rate,
        epochs=num_epochs,
        steps_per_epoch=math.ceil(len(dset_train) / batch_size),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dset_train,
        eval_dataset=dset_val,
        callbacks=[early_stopping_callback, tracking_callback],
        optimizers=(optimizer, scheduler),
    )
    # Remove codecarbon callback only if it's present in the integrations mapping
    if "codecarbon" in INTEGRATION_TO_CALLBACK:
        try:
            trainer.remove_callback(INTEGRATION_TO_CALLBACK["codecarbon"])
        except Exception:
            # If removal fails for any reason, continue without crashing
            pass

    trainer.train()

    print("+" * 20, f"Test MSE after few-shot {fewshot_percent}% fine-tuning", "+" * 20)
    trainer.model.loss = "mse"
    output = trainer.evaluate(dset_test)
    print(output)
    print("+" * 60)

    predictions_dict = trainer.predict(dset_test)
    print(predictions_dict.predictions[0].shape)
    print(predictions_dict.predictions[1].shape)

    plot_predictions(
        model=trainer.model,
        dset=dset_test,
        plot_dir=os.path.join(OUT_DIR, dataset_name),
        plot_prefix="test_fewshot",
        indices=[685, 118, 902, 1984, 894, 967, 304, 57, 265, 1015],
        channel=0,
    )

# ------------------------------
# Run examples
# ------------------------------

# Note: earlier versions called `zeroshot_eval` / `fewshot_finetune_eval` here
# with incorrect/missing positional arguments. The proper run block is below
# (there is a second `if __name__ == "__main__":` further down which
# provides the correct `data`, `column_specifiers` and `split_config` args).
# To avoid accidental incorrect invocation, this block was removed.

if __name__ == "__main__":
    # ------------------------------
    # Zero-shot evaluation (ETTh1)
    # ------------------------------
    zeroshot_eval(
        data=data_etth,
        column_specifiers=column_specifiers_etth,
        split_config=split_config_etth,
        dataset_name=TARGET_DATASET,
        batch_size=64,
        context_length=CONTEXT_LENGTH,
        forecast_length=PREDICTION_LENGTH
    )

    # ------------------------------
    # Few-shot evaluation (ETTh1)
    # ------------------------------
    fewshot_finetune_eval(
        data=data_etth,
        column_specifiers=column_specifiers_etth,
        split_config=split_config_etth,
        dataset_name=TARGET_DATASET,
        batch_size=64,
        fewshot_percent=5,
        learning_rate=0.001,
        context_length=CONTEXT_LENGTH,
        forecast_length=PREDICTION_LENGTH,
        num_epochs=50,
        freeze_backbone=True,
        save_dir=OUT_DIR
    )

    # ------------------------------
    # Zero-shot evaluation (Custom CSV)
    # ------------------------------
    # Uncomment if you want to run zero-shot on your custom dataset
    # zeroshot_eval(
    #     data=data_custom,
    #     column_specifiers=column_specifiers_custom,
    #     split_config=split_config_custom,
    #     dataset_name="custom_dataset",
    #

# Zero-shot on custom dataset
# zeroshot_eval(data_custom, column_specifiers_custom, split_config_custom, "custom_dataset", batch_size=64)

# Few-shot on custom dataset
# fewshot_finetune_eval(data_custom, column_specifiers_custom, split_config_custom, "custom_dataset", batch_size=64, fewshot_percent=5, learning_rate=0.001)
