import chess
from chess_nn import fen_to_vector

with open("2014_training_data.txt", "w") as outfile:
    with open("2014_board_data.txt", "r") as infile:
        boards = infile.readlines()
        count = 0
        for board in boards:
            count += 1
            if count % 1000 == 0:
                print(f"Progress: {count/len(boards)}")
            board = board.split(',')
            outfile.write(board[0]+':')
            outfile.write(str(fen_to_vector(board[1]))+'\n')
