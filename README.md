# Federated Distillation with Flower and PyTorch
Federated Learning involves a decentralized approach to machine learning by training models across multiple devices without transferring the local data to a central server. The Federated Distillation (FedDistill) algorithm is designed to tackle certain vulnerabilities of the federated learning process such as high communication overhead and white-box privacy attacks. In FedDistill, we train simpler models (students) to mimic a more complex model (teacher) in a decentralized setting, and instead of averaging model parameters, we use the outputs (logits) to update the global model.


## Datasets
[MNIST:](https://yann.lecun.com/exdb/mnist/) A dataset of 60,000 28x28 grayscale images of handwritten digits (0 to 9), along with a test set of 10,000 images. 

[EMNIST Balanced:](https://www.nist.gov/itl/products-and-services/emnist-dataset) An extension of MNIST that includes handwritten alphabets (A to Z) in addition to digits, and has 47 balanced classes. 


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


## References
1. [On-device Federated Learning with Flower](https://arxiv.org/pdf/2104.03042)
2. [Communication-Efficient On-Device Machine Learning: Federated Distillation and Augmentation under Non-IID Private Data](https://arxiv.org/pdf/1811.11479)
3. [Federated Knowledge Distillation](https://arxiv.org/pdf/2011.02367)