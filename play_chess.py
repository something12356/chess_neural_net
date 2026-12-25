from pathlib import Path
import tkinter as tk
from tkinter import simpledialog

import chess
import chess.svg
import torch
from torch import nn

from chess_nn import MLP, fen_to_vector


checkpoint = Path(__file__).with_name("finetuned_chess.pt")
# Training saved the whole model with MLP defined in the __main__ module.
with torch.serialization.safe_globals([
    (MLP, "__main__.MLP"), (MLP, "chess_nn.MLP"),
    nn.Sequential, nn.Linear, nn.BatchNorm1d, nn.ReLU, nn.Tanh,
]):
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
model.eval()


@torch.inference_mode()
def inference(fen: str) -> float:
    inputs = torch.tensor(fen_to_vector(fen), dtype=torch.float32).unsqueeze(0)
    return model(inputs).item()


def save_board_svg(board: chess.Board) -> None:
    svg = chess.svg.board(
        board,
        orientation=chess.BLACK,
        lastmove=board.peek() if board.move_stack else None,
        size=480,
    )
    Path("live_board.svg").write_text(svg, encoding="utf-8")


def choose_engine_move(board: chess.Board) -> chess.Move:
    scores = {}
    for move in list(board.legal_moves):
        board.push(move)
        scores[move] = inference(board.fen())
        board.pop()
    return max(scores, key=scores.get)


class ChessWindow:
    margin = 24

    def __init__(self, root: tk.Tk):
        self.root = root
        self.board = chess.Board()
        self.selected = None
        self.square_size = 64
        self.board_x = self.margin
        self.board_y = 0
        self.status = tk.StringVar(root, "White is thinking…")
        self.evaluation = tk.StringVar(root)

        root.title("Chess · Play as Black")
        root.geometry("760x800")
        root.attributes("-fullscreen", True)
        root.bind("<Escape>", lambda event: root.attributes("-fullscreen", False))
        root.bind("<F11>", lambda event: root.attributes("-fullscreen", not root.attributes("-fullscreen")))

        footer = tk.Frame(root, bg="#202124")
        footer.pack(side="bottom", fill="x")
        tk.Label(footer, textvariable=self.status, bg="#202124", fg="white",
                 anchor="w", padx=12, pady=8).pack(side="left", fill="x", expand=True)
        tk.Label(footer, textvariable=self.evaluation, bg="#202124", fg="white",
                 anchor="e", padx=12, pady=8).pack(side="right")

        self.canvas = tk.Canvas(root, bg="#202124", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.resize_board)
        self.canvas.bind("<Button-1>", self.on_click)

        self.update_evaluation()
        save_board_svg(self.board)
        root.after(30, self.play_engine_turn)

    def resize_board(self, event):
        self.square_size = max(1, (min(event.width, event.height) - self.margin) // 8)
        board_size = 8 * self.square_size
        self.board_x = (event.width - board_size - self.margin) // 2 + self.margin
        self.board_y = (event.height - board_size - self.margin) // 2
        self.draw_board()

    def draw_board(self):
        self.canvas.delete("all")
        destinations = {
            move.to_square for move in self.board.legal_moves
            if move.from_square == self.selected
        }
        last_move = self.board.peek() if self.board.move_stack else None
        size = self.square_size
        piece_font = ("DejaVu Sans", max(1, size // 2))
        marker_radius = max(2, size // 9)

        for index in range(8):
            self.canvas.create_text(self.board_x - self.margin / 2, self.board_y + (index + 0.5) * size,
                                    text=str(index + 1), fill="white")
            self.canvas.create_text(self.board_x + (index + 0.5) * size, self.board_y + 8 * size + self.margin / 2,
                                    text=chess.FILE_NAMES[7 - index], fill="white")

        for square in chess.SQUARES:
            file = chess.square_file(square)
            rank = chess.square_rank(square)
            x = self.board_x + (7 - file) * size
            y = self.board_y + rank * size
            colour = "#ffce9e" if (file + rank) % 2 else "#d18b47"
            if last_move and square in (last_move.from_square, last_move.to_square):
                colour = "#b9bc62"
            if square == self.selected:
                colour = "#8fbd78"
            self.canvas.create_rectangle(x, y, x + size, y + size, fill=colour, width=0)
            piece = self.board.piece_at(square)
            if piece:
                self.canvas.create_text(x + size / 2, y + size / 2,
                                        text=piece.unicode_symbol(), font=piece_font)
            if square in destinations:
                if piece:
                    self.canvas.create_oval(x + 4, y + 4, x + size - 4, y + size - 4,
                                            outline="#426843", width=3)
                else:
                    cx, cy = x + size / 2, y + size / 2
                    self.canvas.create_oval(cx - marker_radius, cy - marker_radius,
                                            cx + marker_radius, cy + marker_radius,
                                            fill="#426843", width=0)

    def on_click(self, event):
        if self.board.turn != chess.BLACK or self.board.is_game_over():
            return
        column = (event.x - self.board_x) // self.square_size
        rank = (event.y - self.board_y) // self.square_size
        if not 0 <= column < 8 or not 0 <= rank < 8:
            return
        square = chess.square(7 - column, rank)
        piece = self.board.piece_at(square)
        if piece and piece.color == chess.BLACK:
            self.selected = None if self.selected == square else square
            self.status.set("Your turn (Black)")
            self.draw_board()
            return
        if self.selected is None:
            return

        candidates = [move for move in self.board.legal_moves
                      if move.from_square == self.selected and move.to_square == square]
        if not candidates:
            self.status.set("Choose a highlighted square or select another piece.")
            return
        move = candidates[0]
        if move.promotion:
            choice = simpledialog.askstring("Promotion", "Promote to Q, R, B, or N:", parent=self.root)
            if choice is None:
                return
            for candidate in candidates:
                if chess.piece_symbol(candidate.promotion) == choice.strip().lower():
                    move = candidate
                    break
            else:
                self.status.set("Choose Q, R, B, or N to promote.")
                return

        self.selected = None
        self.board.push(move)
        self.refresh_after_move("White is thinking…")
        if not self.board.is_game_over():
            self.root.after(30, self.play_engine_turn)

    def play_engine_turn(self):
        move = choose_engine_move(self.board)
        notation = self.board.san(move)
        self.board.push(move)
        self.refresh_after_move(f"White played {notation}. Your turn (Black).")

    def refresh_after_move(self, message: str):
        self.draw_board()
        save_board_svg(self.board)
        self.update_evaluation()
        outcome = self.board.outcome()
        self.status.set(f"Game over · {outcome.result()}" if outcome else message)

    def update_evaluation(self):
        score = inference(self.board.fen())
        self.evaluation.set(f"Model eval (White)  {score:+.3f}")


def main():
    root = tk.Tk()
    ChessWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
