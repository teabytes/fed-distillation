import flwr as fl
from client import client_fn
from strategies.feddistil import FedDistill

client_resources = None

history = fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=2,
    config=fl.server.ServerConfig(num_rounds=2),
    strategy=FedDistill(),
    client_resources=client_resources,
)
