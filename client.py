import copy

import flwr as fl
import torch

from config import load_global_config
from models import ClientNN, agg_func, get_parameters, set_parameters, test, train

config = load_global_config()
DEVICE = config.train.device
EPOCHS = config.train.num_client_epochs

trainloaders = torch.load("tensors/trainloaders.pt")
valloaders = torch.load("tensors/valloaders.pt")
testloader = torch.load("tensors/testloader.pt")


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, net, trainloader, valloader):
        self.logits = None
        self.global_logits = None
        self.cid = cid
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader

    def get_parameters(self, config):
        return get_parameters(self.net)

    def fit(self, parameters, config):
        if "global_logits" in config.keys():
            self.global_logits = copy.deepcopy(config["global_logits"])
        set_parameters(self.net, parameters)
        logits, loss, acc = train(
            self.net, self.trainloader, self.global_logits, epochs=EPOCHS
        )

        # Aggregate (compute mean) logits belonging to each
        # class and send them to the server
        self.logits = agg_func(logits)

        return (
            get_parameters(self.net),
            len(self.trainloader.dataset),
            {"cid": self.cid, "logits": self.logits, "loss": loss, "accuracy": acc},
        )

    def evaluate(self, parameters, config):
        set_parameters(self.net, parameters)
        loss, accuracy = test(self.net, self.valloader, self.global_logits)
        return float(loss), len(self.valloader.dataset), {"accuracy": float(accuracy) , "cid": self.cid }


def client_fn(cid) -> fl.client.Client:
    net = ClientNN().to(DEVICE)
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(cid, net, trainloader, valloader).to_client()
