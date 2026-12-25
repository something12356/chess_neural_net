import chess
from chess_nn import PIECE_DICT
from struct import Struct

def board_to_vector(position: chess.Board) -> list[int]:
    vector = [0] * 64
    for square, piece in position.piece_map().items():
        vector[chess.square_mirror(square)] = PIECE_DICT[piece.symbol()]

    ep_square = position.ep_square if position.has_legal_en_passant() else None
    vector.extend([
        int(position.has_kingside_castling_rights(chess.WHITE)),
        int(position.has_queenside_castling_rights(chess.WHITE)),
        int(position.has_kingside_castling_rights(chess.BLACK)),
        int(position.has_queenside_castling_rights(chess.BLACK)),
        int(position.turn == chess.BLACK),
        -1 if ep_square is None else chess.square_mirror(ep_square),
    ])
    return vector

def main():
    record = Struct("71b")

    count = 0
    with open("2014_training_data.bin", "wb") as outfile:
        with open("stripped_lichess_2014.pgn", "r") as infile:
            games = infile.readlines()
            print(f"number of games: {len(games)}")
            for game in games:
                count += 1
                if count % 1000 == 0:
                    print(f"Progress: {count/len(games)}")
                game = game.split(": ")
                outcome = game[0]
                label = int(outcome)

                board = chess.Board()

                moves = game[1].split()
                outfile.write(record.pack(label, *board_to_vector(board)))

                for move in moves:
                    board.push_san(move)
                    outfile.write(record.pack(label, *board_to_vector(board)))

if __name__ == "__main__":
    main()