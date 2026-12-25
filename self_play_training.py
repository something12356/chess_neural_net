import chess
import chess.svg
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
import random
import copy

from chess_nn import MLP
from pgn_to_board_data import board_to_vector

checkpoint = Path(__file__).with_name("pretrained_chess.pt")
# Training saved the whole model with MLP defined in the __main__ module.
with torch.serialization.safe_globals([
    (MLP, "__main__.MLP"), (MLP, "chess_nn.MLP"),
    nn.Sequential, nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Tanh,
]):
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
model.eval()

def inference(fen: str, old=False) -> float:
    inputs = torch.tensor(board_to_vector(fen), dtype=torch.float32).unsqueeze(0)

    if old:
        return old_model(inputs)
    
    return model(inputs)

def engine_move(board, colour, old):
    moves = [str(move) for move in board.legal_moves]
    boards_dict = {i:0 for i in range(len(moves))}
    for i, move in enumerate(moves, 0):
        board.push_san(move)
        boards_dict[i] = inference(board, old)
        board.pop()

    if colour == "black":
        engine_move = moves[min(boards_dict, key=boards_dict.get)]

    if colour == "white":
        engine_move = moves[max(boards_dict, key=boards_dict.get)]

    return engine_move

def random_move(board):
    moves = [str(move) for move in board.legal_moves]
    move = random.choice(moves)
    return move

num_of_training_runs = 300
batch_size = 10

## Time until we replace the old model with an updated version
replacement_time = 100
replacement_counter = 0
old_model = copy.deepcopy(model).eval().requires_grad_(False)

optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)

for i in range(num_of_training_runs):
    if replacement_counter % replacement_time == 0:
        old_model.load_state_dict(model.state_dict())
        replacement_counter = 0

    loss = 0.0
    optimiser.zero_grad()
    for j in range(batch_size):
        board = chess.Board()
        history = []

        with torch.no_grad():
            random_num = random.randint(0, 10)
            old_model_colour = random.choice(["white", "black"])
            count = 0
            while not board.is_game_over():

                # Inject random moves until some point in the game and start the history from there
                if count < random_num:
                    board.push_san(random_move(board))

                if count >= random_num:
                    history.append(board_to_vector(board))
                    colour = "white" if board.turn == chess.WHITE else "black"
                    old = True if colour == old_model_colour else False
                    board.push_san(engine_move(board, colour, old))

                count += 1

        result = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}[board.result()]

        if history != []:
            if result != 0.0:
                positions = torch.tensor(history, dtype=torch.float32)
                scores = model(positions)
                targets = torch.full_like(scores, result)
                loss += F.mse_loss(scores, targets)
                print(f"Random number: {random_num}")
                print(f"Random colour: {random_colour}")
                print(f"Old colour: {old_model_colour}")
                print(f"Winner: { {-1.0: "black", 1.0: "white"}[result]}")
                print('---')

            else:
                positions = torch.tensor(history, dtype=torch.float32)
                scores = model(positions)
                targets = torch.full_like(scores, result)
                loss += 0.001*F.mse_loss(scores, targets)

       

    loss.backward()
    optimiser.step()

    print(i)
    print(f"Loss: {loss.item()}")
    print(f"Replacement time: {replacement_counter}")
    print('---')

    replacement_counter += 1

    torch.save(model, "/home/moth/chess_neural_net/finetuned_chess.pt")