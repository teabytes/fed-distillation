import flwr as fl

from client import client_fn
from config import load_global_config

config = load_global_config()

fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=config.train.num_clients,
    config=fl.server.ServerConfig(num_rounds=config.train.num_rounds),
    client_resources=None,
)
