from collections import OrderedDict
from typing import List
import torch.nn as nn
import torch
import numpy as np
import copy
import logging
from collections import defaultdict

DEVICE = torch.device("cpu")


# Deeper neural network class to be used as teacher:
class DeepNN(nn.Module):
    def __init__(self, num_classes):
        super(DeepNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=3, padding=1),  # Change input channels to 1
            nn.ReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(
                1568, 512
            ),  # Adjust input size based on the output size of the last convolutional layer
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# Lightweight neural network class to be used as student:
class LightNN(nn.Module):
    def __init__(self, num_classes=10):
        super(LightNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # Change input channels to 1
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(
                16 * 7 * 7, 256
            ),  # Adjust input size based on the output size of the last convolutional layer
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def get_parameters(net) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_parameters(net, parameters: List[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def train(net, trainloader, global_logits, epochs: int):
    """Train the network on the training set."""
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.005)  # SGD or Adam
    loss_mse = torch.nn.MSELoss()
    lamda = 1.0  #  Regularization weight
    net.train()

    max_local_epochs = epochs

    logits = defaultdict(list)
    for epoch in range(max_local_epochs):
        correct, total, epoch_loss = 0, 0, 0.0
        for i, (images, labels) in enumerate(trainloader):
            if isinstance( images , list ):
                images[0] = images[0].to(DEVICE)
            else:
                images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            output = net(images)
            loss = criterion(output, labels)

            if global_logits is not None:
                logit_new = copy.deepcopy(output.detach())
                for i, yy in enumerate(labels):
                    y_c = yy.item()
                    if (
                        type(global_logits[y_c] != type([]))
                        and global_logits[y_c] is not None
                    ):
                        logit_new[i, :] = global_logits[y_c].data
                loss += loss_mse(logit_new, output) * lamda

            for i, yy in enumerate(labels):
                y_c = yy.item()
                logits[y_c].append(output[i, :].detach().data)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Metrics
        epoch_loss += loss
        total += labels.size(0)
        correct += (torch.argmax(output.data, 1)[1] == labels).sum().item()
    epoch_loss /= len(trainloader.dataset)
    epoch_acc = correct / total
    logging.info(f"Epoch {epoch+1}: train loss {epoch_loss}, accuracy {epoch_acc}")

    return logits


def test(net, testloader, global_logits):
    """Evaluate the network on the entire test set."""
    criterion = torch.nn.CrossEntropyLoss()
    correct, total, loss = 0, 0, 0.0
    losses = 0
    loss_mse = torch.nn.MSELoss()
    lamda = 1.0  #  Regularization weight
    net.eval()
    with torch.no_grad():
        for images, labels in testloader:
            if isinstance( images , list ):
                images[0] = images[0].to(DEVICE)
            else:
                images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            output = net(images)
            loss = criterion(output, labels)

            if global_logits is not None:
                logit_new = copy.deepcopy(output.detach())
                for i, yy in enumerate(labels):
                    y_c = yy.item()
                    if (
                        not isinstance( global_logits[y_c] , list )
                        and global_logits[y_c] is not None
                    ):
                        logit_new[i, :] = global_logits[y_c].data
                loss += loss_mse(logit_new, output) * lamda

            total += labels.shape[0]
            losses += loss.item() * labels.shape[0]

            correct += (torch.argmax(output.data, 1)[1] == labels).sum().item()

    loss = losses / len(testloader.dataset)
    accuracy = correct / total

    return loss, accuracy


def agg_func(logits):
    """
    Returns the average of the weights.
    """

    for [label, logit_list] in logits.items():
        if len(logit_list) > 1:
            logit = 0 * logit_list[0].data
            for i in logit_list:
                logit += i.data
            logits[label] = logit / len(logit_list)
        else:
            logits[label] = logit_list[0]

    return logits
