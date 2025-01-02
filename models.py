import copy
from collections import defaultdict
from typing import List, OrderedDict

import numpy as np
import torch
import torch.nn as nn
import argparse


def parse_args():
    parser = argparse.ArgumentParser("Train a model with specified configurations.")
    parser.add_argument("--device", type=str, required=True, help="Device to run the model on.")
    parser.add_argument("--num_classes", type = int , required = True, help = "Number of classes.")
    parser.add_argument("--lambda_", type = float, required = True, help = "Lambda parameter.")

    return parser.parse_args()

args  = parse_args()

NUM_CLASSES = args.num_classes
DEVICE = args.device
LAMBDA = args.lambda_

class ClientNN(nn.Module):
    def __init__(self):
        super(ClientNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(
                784, 64
            ),  # Adjust input size based on the output size of the last convolutional layer
            nn.ReLU(),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x):
        # x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_parameters(net) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def train(net, trainloader, global_logits, epochs: int):
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    loss_mse = torch.nn.MSELoss()
    net.train()

    max_local_epochs = epochs

    logits = defaultdict(list)
    for epoch in range(max_local_epochs):
        correct, total, epoch_loss = 0, 0, 0.0
        for i, (images, labels) in enumerate(trainloader):
            if isinstance(images, list):
                images[0] = images[0].to(DEVICE)
            else:
                images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            output = net(images)
            loss = criterion(output, labels) * (1 - LAMBDA)

            if global_logits is not None:
                logit_new = copy.deepcopy(output.detach())
                for i, yy in enumerate(labels):
                    y_c = yy.item()
                    if (
                        type(global_logits[y_c] != type([]))
                        and global_logits[y_c] is not None
                    ):
                        logit_new[i, :] = global_logits[y_c].data
                loss += loss_mse(logit_new, output) * LAMBDA

            for i, yy in enumerate(labels):
                y_c = yy.item()
                logits[y_c].append(output[i, :].detach().data)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        epoch_loss += loss
        total += labels.size(0)
        correct += (torch.argmax(output.data, 1) == labels).sum().item()
    epoch_loss /= len(trainloader)
    epoch_acc = correct / total

    return logits, epoch_loss, epoch_acc


def set_parameters(net, parameters: List[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def test(net, testloader, global_logits):
    """Evaluate the network on the entire test set."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    total = 0
    losses = 0
    loss_mse = torch.nn.MSELoss()
    net.eval()
    with torch.no_grad():
        for images, labels in testloader:
            if isinstance(images, list):
                images[0] = images[0].to(DEVICE)
            else:
                images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            output = net(images)
            loss = criterion(output, labels) * (1 - LAMBDA)

            if global_logits is not None:
                logit_new = copy.deepcopy(output.detach())
                for i, yy in enumerate(labels):
                    y_c = yy.item()
                    if (
                        not isinstance(global_logits[y_c], list)
                        and global_logits[y_c] is not None
                    ):
                        logit_new[i, :] = global_logits[y_c].data
                loss += loss_mse(logit_new, output) * LAMBDA

            total += labels.size(0)
            losses += loss.item()
            correct += (torch.argmax(output.data, 1) == labels).sum().item()

    loss = losses / len(testloader)
    accuracy = correct / total
    return loss, accuracy


def agg_func(logits):
    for [label, logit_list] in logits.items():
        if len(logit_list) > 1:
            logit = 0
            for i in logit_list:
                logit += i.data
            logits[label] = logit / len(logit_list)
        else:
            logits[label] = logit_list[0]

    return logits
