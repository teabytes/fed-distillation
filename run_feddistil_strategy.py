import flwr as fl

from client import client_fn
from config import load_global_config
from strategies.feddistil import FedDistill

client_resources = None
config = load_global_config()

history = fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=config.train.num_clients,
    config=fl.server.ServerConfig(num_rounds=config.train.num_rounds),
    strategy=FedDistill(),
    client_resources=client_resources,
)
