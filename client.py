import copy
import torch.nn as nn
import torch
from models import LightNN
from models import set_parameters, get_parameters, agg_func, train, test
import flwr as fl
import logging

DEVICE = torch.device("cpu")

trainloaders = torch.load("tensors/trainloaders.pt")
valloaders = torch.load("tensors/valloaders.pt")
testloader = torch.load("tensors/testloader.pt")


class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, net, trainloader, valloader):
        self.logits = None
        self.global_logits = None
        self.loss_mse = nn.MSELoss()

        self.cid = cid
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader

        self.local_epochs = 1  # defalut to 1
        self.lamda = 1.0  #  Regularization weight
        self.device = DEVICE

        self.loss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.net.parameters(), lr=0.005)

    def set_logits(self, global_logits):
        self.global_logits = copy.deepcopy(global_logits)

    def get_parameters(self, config):
        logging.info(f"[Client {self.cid}] get_parameters")
        return get_parameters(self.net)

    def fit(self, parameters, config):
        logging.info(f"[Client {self.cid}] fit, config: {config}")
        set_parameters(self.net, parameters)
        if "global_logits" in config.keys():
            self.global_logits = copy.deepcopy(config["global_logits"])
        logits = train(self.net, self.trainloader, self.global_logits, epochs=1)

        self.logits = agg_func(logits)

        return (
            get_parameters(self.net),
            len(self.trainloader),
            {"cid": self.cid, "logits": self.logits},
        )

    def evaluate(self, parameters, config):
        logging.info(f"[Client {self.cid}] evaluate, config: {config}")
        set_parameters(self.net, parameters)
        loss, accuracy = test(self.net, self.valloader, self.global_logits)

        return float(loss), len(self.valloader), {"accuracy": float(accuracy)}


def client_fn(cid) -> fl.client.Client:
    net = LightNN().to(DEVICE)
    trainloader = trainloaders[int(cid)]
    valloader = valloaders[int(cid)]
    return FlowerClient(cid, net, trainloader, valloader).to_client()
