import chess
import chess.svg
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

PIECE_DICT = {
    'p' : -1,
    'b' : -2,
    'n' : -3,
    'r' : -4,
    'q' : -5,
    'k' : -6,
    'P' : 1,
    'B' : 2,
    'N' : 3,
    'R' : 4,
    'Q' : 5,
    'K' : 6
}


def fen_to_vector(fen: str) -> list[int]:
    """Encode a FEN as 64 squares (a8 to h1), KQkq flags, turn, and en passant.

    Turn is 0 for White and 1 for Black. The en passant target uses the
    same square indices as the piece entries, with -1 for no target.
    """
    position = chess.Board(fen)
    vector = [0] * 64
    for square, piece in position.piece_map().items():
        # python-chess starts at a1. Mirroring the rank starts at a8.
        vector[chess.square_mirror(square)] = PIECE_DICT[piece.symbol()]

    vector.extend([
        int(position.has_kingside_castling_rights(chess.WHITE)),
        int(position.has_queenside_castling_rights(chess.WHITE)),
        int(position.has_kingside_castling_rights(chess.BLACK)),
        int(position.has_queenside_castling_rights(chess.BLACK)),
        int(position.turn == chess.BLACK),
        -1 if position.ep_square is None else chess.square_mirror(position.ep_square),
    ])
    return vector

class MLP(nn.Module):
    def __init__(self, out1, out2, out3):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(70, out1), nn.BatchNorm1d(out1), nn.Tanh(), 
            nn.Linear(out1, out2), nn.BatchNorm1d(out2), nn.Tanh(), 
            nn.Linear(out2, out3), nn.BatchNorm1d(out3), nn.Tanh(), 
            nn.Linear(out3, 1)
        )

    def forward(self, x):
        return self.layers(x)

if __name__ == "__main__":
    mlp = MLP(256, 512, 256)

    print("start")

    path = Path("2014_training_data.bin")
    rows = path.stat().st_size // 71
    data = torch.from_file(str(path), size=rows * 71, dtype=torch.int8)
    train_loader = DataLoader(data.reshape(rows, 71), batch_size=1024, shuffle=True, drop_last=True)

    loss_func = nn.MSELoss()
    optimiser = torch.optim.Adam(mlp.parameters(), lr=1e-4)

    batch_loss = 0.0
    for epoch in range(1):
        for i, batch in enumerate(train_loader, 0):
            batch = batch.float()
            labels, inputs = batch[:, :1], batch[:, 1:]
            optimiser.zero_grad() # really important to remember this!

            outputs = mlp(inputs)

            loss = loss_func(outputs, labels)
            loss.backward() #backprop :D
            optimiser.step()

            batch_loss += loss.item()

            if i % 100 == 0:
                print(f"Epoch: {epoch}\nBatch: {i}\nLoss: {batch_loss/100}")
                batch_loss = 0.0

    print("done training!")

    torch.save(mlp, "/home/moth/chess_neural_net/pretrained_chess.pt")
