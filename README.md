# Federated Distillation with Flower and PyTorch

## Setup

### For MNIST dataset

```
$> python -m venv .venv
$> source .venv/bin/activate
$> pip install -r requirements.txt
$> python3 load_mnist_data.py
$> python3 run_feddistil_strategy.py
```

## Scripts

* `client.py`: Flower client module
* `models.py`: Define `DeepNN` and `LightNN` and associated functions
* `load_mnist_data.py`: Load and build PyTorch `DataLoader`s for MNIST dataset (auto-downloaded)
* `run_default_strategy.py`: Starts simulation with Flower's default aggregation strategy
* `run_feddistil_strategy.py`: Starts simulation with own custom-built strategy for federated distillation
* `strategies/feddistil.py`: Federated distillation strategy for Flower

## Hello