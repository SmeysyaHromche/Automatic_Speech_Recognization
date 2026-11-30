# SFC-2026 / Automatic Speech Recognition (ASR)

## Overview
Author: Myron Kukhta (xkukht01)

Date: 01.12.2026

This project explores Automatic Speech Recognition (ASR) using a CNN + BiLSTM architecture with CTC loss. The main objective is to investigate the impact of architectural modifications on speech recognition performance. The project demonstrates the potential of classical ASR architectures under limited training data and computational resources.

## Installation and Setup

This project is implemented in Python 3 using the PyTorch deep learning framework and additional libraries for audio processing, data preparation, model training, and evaluation.

To set up the project, it is recommended to create a Python virtual environment and install all required dependencies.

### Linux Setup

1. Navigate to the project directory:

   ```bash
   cd SFC
   ```

2. Create a virtual environment:

   ```bash
   python3 -m venv .venv
   ```

3. Activate the virtual environment:

   ```bash
   source .venv/bin/activate
   ```

4. Upgrade the package manager:

   ```bash
   pip install --upgrade pip
   ```

5. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

To deactivate the virtual environment, run:

```bash
deactivate
```

A CUDA-compatible NVIDIA GPU is recommended for model training to reduce training time.

## Training and Evaluation

After setting up the virtual environment and installing all required dependencies, the model can be trained or evaluated using the following commands from the project root directory.

### Training

To start model training, run:

```bash
python3 -m src.train_model -c configs/train_baseline.yaml
```

### Evaluation

To evaluate the trained model, run:

```bash
python3 -m src.test_model -c configs/test_baseline.yaml
```

The `-c` argument specifies the path to a YAML configuration file. To select different configurations and model parameters, you can choose from the pre-built configuration file examples in the `configs/` directory.

## Pre-trained Models

## Pre-trained Models

The project provides two trained model checkpoints publicly available on Hugging Face Hub:

- **Baseline model** — the original CNN + BiLSTM architecture.
- **Improved model** — the best-performing model obtained during the experiments, using GELU activation and a deeper residual encoder.

After installing the project dependencies, both model checkpoints can be downloaded directly from the command line. Run the following command from the project root directory:

```bash
mkdir -p models
hf download USERNAME/SFC-ASR --local-dir models
```

All model files will be automatically downloaded to the `models/` directory. No authentication is required.

Each model has a corresponding example YAML configuration file (`configs/`) that specifies its architecture, training parameters, and other relevant settings.

The downloaded model weights can be used with the `src.test_model` module to reproduce and verify the reported evaluation results without retraining the models from scratch.

## Configuration Files

The project provides two YAML configuration templates, one for each execution mode: training and evaluation.

The following sections describe the structure and parameters of both configuration files, allowing users to customize model architectures, training settings, and evaluation parameters to conduct their own experiments.

### Train Configuration File

The training configuration file is divided into several sections, allowing users to independently customize the training process, model architecture, decoding strategy, data preprocessing, and experiment logging.

### Configuration Structure

Example in `configs/train_best.yaml`

### General Training Settings

```yaml
batch_size: 16          # Number of samples per batch
device: "cuda:0"        # Device used for training. Use "cuda" or "cpu"
epochs: 30              # Number of training epochs
lr: 0.001               # Initial learning rate
lr_scheduler: True      # Enable learning rate scheduling.
optimizer: "adamw"      # Optimization algorithm. Use "adam" or "adamw"
max_steps_per_epoch: -1 # Use N batches in each epoch. For all batches use -1.
```

### Encoder Configuration

The encoder extracts acoustic features using convolutional layers and residual blocks.

```yaml
encoder:
  normalization: "batch"      # Normalization method. Use "batch" or "group" (only 8 by default)
  activation_fn: "gelu"       # Activation function. Use "relu" or "gelu"
  n_mel: 80                   # Number of input Mel bands
  d_model: 256                # Output feature dimension
  channels: [32, 64]          # Channels in each CNN stage
  strides: [2, 2]             # Stride in each CNN stage
  res_blocks_per_stage: [2, 2] # Residual blocks in each stage
```

The number of convolutional stages is defined by the `channels` list. The `channels`, `strides`, and `res_blocks_per_stage` lists should have the same length.

### Decoder Configuration

The decoder processes the acoustic representations produced by the encoder and generates token-level predictions for CTC decoding.

```yaml
decoder:
  rnn: "lstm"          # Recurrent network type. Use "lstm" or "gru"
  hidden_size: 256     # Hidden state dimension
  num_layer: 2         # Number of recurrent layers
  norm: false          # Enable decoder normalization after RNN
  projection: "linear" # Output projection type. Use "linear" or "unlinear"
```

### Search Configuration

Defines the strategy used to convert model predictions into text sequences.

```yaml
search:
  search_policy: "greedy" # Decoding strategy. Use "greedy" or "beam"
  beam_width: 1           # Number of beam search hypotheses
```

Greedy decoding selects the most probable token at each time step, while beam search considers multiple candidate sequences.

The `beam_width` parameter is relevant when beam search is enabled.

### Training Data Configuration

Defines the training dataset, data augmentation, and acoustic feature extraction parameters. Dataset name and split derive from [LibriSpeech ASR dataset](https://huggingface.co/datasets/openslr/librispeech_asr) .

```yaml
train_data:
  dataset_name: "clean" # Dataset configuration.
  split: "train.100"    # Training dataset split.
  shuffle_seeds: 42     # Random seed for dataset shuffling

  augmentation:
    enable: True        # Enable audio augmentation
    mel_enable: True    # Enable Mel-level augmentation

  mel:
    sr: 16000           # Sampling rate (Hz)
    n_fft: 400          # FFT size
    hop_len: 160        # Hop length in samples
    n_mels: 80          # Number of Mel frequency bands
```

### Validation Data Configuration

Defines the dataset used to evaluate model performance during training.

```yaml
validation_data:
  dataset_name: "clean"
  split: "validation"
  shuffle_seeds: 42

  augmentation:
    enable: False
    mel_enable: False

  mel:
    sr: 16000
    n_fft: 400
    hop_len: 160
    n_mels: 80
```

Data augmentation is disabled during validation to ensure consistent model evaluation.

The Mel spectrogram parameters should remain consistent between training and validation. Additionally, `n_mels` must match the encoder's `n_mel` parameter.

### Logging Configuration

Controls experiment monitoring, console output, and model checkpoint storage.

```yaml
logging_config:
  # Console logging
  log_in_cli: True
  log_in_cli_per_step: False
  log_in_cli_shape_output_batch: False

  # Weights & Biases integration
  wandb_enable: True
  wandb_project_name: "SFC"
  wandb_experiment_name: "baseline_best_deep_gelu"

  # Logging frequency
  logging_each_n_step: 50
  random_gen_output: 3

  # Output paths
  path_to_log_file: ".logs/log_train_best_deep_gelu.txt"
  path_to_best_model: ".models/exp1/best_model_best_deep_gelu.pt"
  path_to_last_model: ".models/exp1/last_model_best_deep_gelu.pt"
```

## Test Configuration File

Example in `configs/test_best.yaml`

### General Test Settings

```yaml
batch_size: 16  # Number of samples per batch
device: "cuda:0" # Device used for evaluation. Use "cuda" or "cpu"

path_to_weights: "models/best_model.pt" # Path to the trained model weights
```

The model weights must correspond to the architecture specified in the `encoder` and `decoder` sections.

### Encoder Configuration

Defines the encoder architecture used to extract acoustic features. These parameters must match the configuration used during model training.

```yaml
encoder:
  normalization: "batch"       # Normalization method. Use "batch" or "group" (8 groups by default)
  activation_fn: "gelu"        # Activation function. Use "relu" or "gelu"
  n_mel: 80                    # Number of input Mel bands
  d_model: 256                 # Output feature dimension
  channels: [32, 64]           # Channels in each CNN stage
  strides: [2, 2]              # Stride in each CNN stage
  res_blocks_per_stage: [2, 2] # Residual blocks in each stage
```

The `channels`, `strides`, and `res_blocks_per_stage` lists should have the same length.

### Decoder Configuration

Defines the recurrent network and output projection used to generate token-level predictions for CTC decoding.

```yaml
decoder:
  rnn: "lstm"          # Recurrent network type. Use "lstm" or "gru"
  hidden_size: 256     # Hidden state dimension
  num_layer: 2         # Number of recurrent layers
  norm: false          # Enable decoder normalization after RNN
  projection: "linear" # Output projection type. Use "linear" or "unlinear"
```

Similarly to the encoder, the decoder configuration must match the architecture of the trained model.

### Search Configuration

Defines the strategy used to convert model predictions into text sequences.

```yaml
search:
  search_policy: "greedy" # Decoding strategy. Use "greedy" or "beam"
  beam_width: 1           # Number of beam search hypotheses
```

The `beam_width` parameter is relevant when beam search is enabled.

### Test Data Configuration

Defines the test dataset, data augmentation, and acoustic feature extraction parameters. Dataset names and splits are derived from the [LibriSpeech ASR dataset](https://huggingface.co/datasets/openslr/librispeech_asr).

```yaml
test_data:
  dataset_name: "clean" # Dataset configuration
  split: "test"         # Test dataset split
  shuffle_seeds: 42     # Random seed for dataset shuffling

  augmentation:
    enable: False       # Enable audio augmentation
    mel_enable: False   # Enable Mel-level augmentation

  mel:
    sr: 16000           # Sampling rate (Hz)
    n_fft: 400          # FFT size
    hop_len: 160        # Hop length in samples
    n_mels: 80          # Number of Mel frequency bands
```

Data augmentation should be disabled during testing to ensure consistent and reproducible evaluation results.

The Mel spectrogram parameters should match those used during model training. Additionally, `n_mels` must match the encoder's `n_mel` parameter.

### Logging Configuration

Controls experiment monitoring, console output, and logging during model evaluation.

```yaml
logging_config:
  # Console logging
  log_in_cli: True
  log_in_cli_per_step: False
  log_in_cli_shape_output_batch: False

  # Weights & Biases integration
  wandb_enable: False
  wandb_project_name: ""
  wandb_experiment_name: ""

  # Logging frequency
  logging_each_n_step: 50
  random_gen_output: 3

  # Output paths
  path_to_log_file: ""
  path_to_best_model: ""
  path_to_last_model: ""
```

Since no model training is performed during evaluation, the model checkpoint output paths can be left empty. 
