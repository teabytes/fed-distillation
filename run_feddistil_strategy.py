import flwr as fl
import argparse
from client import client_fn
from strategies.feddistil import FedDistill

client_resources = None

def parse_args():
    parser = argparse.ArgumentParser("Run with specified configurations.")
    parser.add_argument("--num_clients", type = int , required = True, help = "Number of clients.")
    parser.add_argument("--num_rounds", type = int, required = True, help = "Number of rounds.")

    return parser.parse_args()

args  = parse_args()

history = fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=args.num_clients,
    config=fl.server.ServerConfig(num_rounds=args.num_rounds),
    strategy=FedDistill(),
    client_resources=client_resources,
)
