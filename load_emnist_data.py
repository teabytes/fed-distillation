import os

import pandas as pd
import torch
from torch.utils.data import DataLoader
import argparse


def parse_args():
    parser = argparse.ArgumentParser("Specify the number of clients")
    parser.add_argument("--num_clients", type = int , required = True, help = "Number of clients.")
    return parser.parse_args()

args  = parse_args()
NUM_CLIENTS = args.num_clients

def load_datasets(data_dir: str):
    if not os.path.isdir(data_dir):
        raise ValueError(f"Data directory '{data_dir}' does not exist.")
    file_paths = [
        os.path.join(data_dir, f"client-{i + 1}.csv") for i in range(NUM_CLIENTS)
    ]
    trainloaders, valloaders, testloaders = [], [], []
    for file_path in file_paths:
        data = pd.read_csv(file_path)
        features = data.drop("Label", axis=1).values  # Extract features
        features = features.reshape((13152, 1, 28, 28))
        labels = data["Label"].values  # Extract labels
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(features).float(), torch.from_numpy(labels).long()
        )
        split_size = int(0.8 * len(dataset))
        train_data, remaining = torch.utils.data.random_split(
            dataset, [split_size, len(dataset) - split_size]
        )
        val_size = int(0.1 * len(remaining))
        test_data, val_data = torch.utils.data.random_split(
            remaining, [val_size, len(remaining) - val_size]
        )
        trainloaders.append(DataLoader(train_data, batch_size=32, shuffle=True))
        valloaders.append(DataLoader(val_data, batch_size=32))
        testloaders.append(DataLoader(test_data, batch_size=32))
    return trainloaders, valloaders, testloaders


# Example usage
data_dir = "emnist/IID"
trainloaders, valloaders, testloaders = load_datasets(data_dir)
if not os.path.exists("tensors"):
    os.mkdir("tensors")
torch.save(trainloaders, "tensors/trainloaders.pt")
torch.save(valloaders, "tensors/valloaders.pt")
torch.save(testloaders, "tensors/testloader.pt")
