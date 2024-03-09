from client import client_fn
import flwr as fl

NUM_ROUNDS = 2
NUM_CLIENTS = 2

fl.simulation.start_simulation(
    client_fn=client_fn,
    num_clients=NUM_CLIENTS,
    config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
    client_resources=None,
)
