import numpy as np


class TicTacToe:

    def __init__(self):

        self.reset()


    # ----------------------------
    # Reset board
    # ----------------------------

    def reset(self):

        self.board = np.zeros((3, 3), dtype=int)


    # ----------------------------
    # Play a move
    # ----------------------------

    def play(self, action, player):

        row = action // 3
        col = action % 3

        if self.board[row][col] != 0:

            return False

        self.board[row][col] = player

        return True


    # ----------------------------
    # Get valid moves
    # ----------------------------

    def valid_moves(self):

        moves = []

        for i in range(3):
            for j in range(3):

                if self.board[i][j] == 0:

                    moves.append(i * 3 + j)

        return moves


    # ----------------------------
    # Check winner
    # ----------------------------

    def winner(self):

        lines = []

        # rows
        lines.extend(self.board)

        # columns
        lines.extend(self.board.T)

        # diagonals
        lines.append(np.diag(self.board))
        lines.append(np.diag(np.fliplr(self.board)))

        for line in lines:

            if abs(sum(line)) == 3:

                return int(np.sign(sum(line)))

        if np.all(self.board != 0):

            return 0

        return None


    # ----------------------------
    # Export board
    # ----------------------------

    def get_board(self):

        return self.board.copy()