import chess
import chess.svg

board = chess.Board()
def save_board(board, name=""):
    name = name + '-'
    with open(name+"board.svg", 'a') as f:
        f.write(chess.svg.board(board, size=400))

board.push_san("e4")
board.push_san("e5")
board.push_san("Qh5")
board.push_san("Nc6")
board.push_san("Bc4")
board.push_san("Nf6")
board.push_san("Qxf7")

print(board)
save_board(board, "scholars")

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
