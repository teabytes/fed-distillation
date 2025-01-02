from collections import defaultdict
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
import numpy as np
import torch
import pprint
from flwr.common import (EvaluateIns, EvaluateRes, FitIns, FitRes, Parameters,
                         Scalar, ndarrays_to_parameters,
                         parameters_to_ndarrays)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy.aggregate import aggregate, weighted_loss_avg


from models import ClientNN, set_parameters, test
import argparse

def parse_args():
    parser = argparse.ArgumentParser("Train a model with specified configurations.")
    parser.add_argument("--num_classes", type = int , required = True, help = "Number of classes.")
    parser.add_argument("--device", type = str , required = True, help = "Device to run the model on.")
    return parser.parse_args()

args  = parse_args()

NUM_CLASSES = args.num_classes
DEVICE = args.device

valloaders = torch.load("tensors/valloaders.pt")


class FedDistill(fl.server.strategy.Strategy):
    def __init__(
        self,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
    ) -> None:
        super().__init__()
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients

        print(
            f"\nFraction ratio / total clients: {self.fraction_fit} / {self.min_fit_clients}"
        )
        print("Finished creating server and clients.")

        self.num_classes = NUM_CLASSES
        self.global_logits = [None for _ in range(self.num_classes)]

        self.eval_gap = 1  # Rounds gap for evaluation

    def __repr__(self) -> str:
        return "FedDistill"

    def initialize_parameters(
        self, client_manager: ClientManager
    ) -> Optional[Parameters]:
        pass

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Configure the next round of training."""

        # Sample clients
        sample_size, min_num_clients = self.num_fit_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )

        # Create custom configs
        n_clients = len(clients)
        half_clients = n_clients // 2
        standard_config = {"lr": 0.005, "global_logits": self.global_logits}
        higher_lr_config = {"lr": 0.01, "global_logits": self.global_logits}
        fit_configurations = []
        for idx, client in enumerate(clients):
            if idx < half_clients:
                fit_configurations.append((client, FitIns(parameters, standard_config)))
            else:
                fit_configurations.append(
                    (client, FitIns(parameters, higher_lr_config))
                )
        return fit_configurations

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate fit results using weighted average."""

        metrics = [metrics for _, metrics in results]
        self.receive_logits(metrics)

        # Aggregate logits received from all clients
        # and assign it to global_logits
        self.global_logits = logit_aggregation(self.uploaded_logits)

        weights_results = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
            for _, fit_res in results
        ]
        parameters_aggregated = ndarrays_to_parameters(aggregate(weights_results))

        # Aggregate training accuracy and loss metrics
        acc_aggregated = weighted_loss_avg(
            [
                (fit_res.num_examples, fit_res.metrics["accuracy"])
                for _, fit_res in results
            ]
        )
        loss_aggregated = weighted_loss_avg(
            [
                (fit_res.num_examples, fit_res.metrics["accuracy"])
                for _, fit_res in results
            ]
        )
        return parameters_aggregated, {
            "accuracy": acc_aggregated,
            "loss": loss_aggregated,
        }

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation losses using weighted average."""

        if not results:
            return None, {}

        loss_aggregated = weighted_loss_avg(
            [
                (evaluate_res.num_examples, evaluate_res.loss)
                for _, evaluate_res in results
            ]
        )
        metrics_aggregated = weighted_loss_avg(
            [
                (evaluate_res.num_examples, evaluate_res.metrics["accuracy"])
                for _, evaluate_res in results
            ]
        )

        pprint.pprint([
                (evaluate_res.metrics["cid"], evaluate_res.loss, evaluate_res.metrics["accuracy"])
                for _, evaluate_res in results
            ])
        return loss_aggregated, {"accuracy": metrics_aggregated}

    def receive_logits(self, clients):
        self.uploaded_ids = []
        self.uploaded_logits = []
        for client in clients:
            self.uploaded_ids.append(client.metrics["cid"])
            self.uploaded_logits.append(client.metrics["logits"])

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager: ClientManager
    ) -> List[Tuple[ClientProxy, EvaluateIns]]:
        """Configure the next round of evaluation."""
        if self.fraction_evaluate == 0.0:
            return []
        config = {}
        evaluate_ins = EvaluateIns(parameters, config)

        # Sample clients
        sample_size, min_num_clients = self.num_evaluation_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=min_num_clients
        )

        # Return client/config pairs
        return [(client, evaluate_ins) for client in clients]

    def evaluate(
        self, server_round: int, parameters: Parameters
    ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
        """Evaluate global model parameters using an evaluation function."""

        print(f"\n-------------Round number: {server_round}-------------")
        print("\nEvaluate personalized models")

        # Reference:
        # https://stackoverflow.com/questions/53376786/convert-byte-array-back-to-numpy-array
        net = ClientNN().to(DEVICE)
        np_params = [
            np.load(BytesIO(parameters.tensors[i]))
            for i in range(len(parameters.tensors))
        ]
        set_parameters(net, np_params)
        net.eval()
        valloader = valloaders[0]
        loss, accuracy = test(net, valloader, self.global_logits)
        return loss, {"accuracy": accuracy}

    def num_fit_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Return sample size and required number of clients."""
        num_clients = int(num_available_clients * self.fraction_fit)
        return max(num_clients, self.min_fit_clients), self.min_available_clients

    def num_evaluation_clients(self, num_available_clients: int) -> Tuple[int, int]:
        """Use a fraction of available clients for evaluation."""
        num_clients = int(num_available_clients * self.fraction_evaluate)
        return max(num_clients, self.min_evaluate_clients), self.min_available_clients


def logit_aggregation(local_logits_list):
    agg_logits_label = defaultdict(list)
    for local_logits in local_logits_list:
        for label in local_logits.keys():
            agg_logits_label[label].append(local_logits[label])

    for [label, logit_list] in agg_logits_label.items():
        if len(logit_list) > 1:
            logit = 0 * logit_list[0].data
            for i in logit_list:
                logit += i.data
            agg_logits_label[label] = logit / len(logit_list)
        else:
            agg_logits_label[label] = logit_list[0].data

    return agg_logits_label
