import logging
import math

import numpy as np

logger = logging.getLogger("OpenGameLearner.MCTS")


class Node:

    def __init__(self, state, parent=None):

        self.state = state
        self.parent = parent

        self.children = {}

        self.visits = 0
        self.value_sum = 0

        self.prior = 0


    @property
    def value(self):

        if self.visits == 0:
            return 0

        return self.value_sum / self.visits


class MonteCarloTreeSearch:

    def __init__(self, model, simulations=200):

        self.model = model
        self.simulations = simulations


    def run(self, board):

        logger.info("Starting MCTS search")

        root = Node(np.array(board).copy())
        valid_moves = self._valid_moves(root.state)

        if not valid_moves:
            logger.warning("MCTS received a full board with no valid moves")
            return None, np.zeros(9).tolist(), root

        policy, _ = self.model.predict(board)

        for action in valid_moves:
            child_state = root.state.copy()
            row, col = divmod(action, 3)
            child_state[row][col] = -1

            root.children[action] = Node(child_state, root)
            root.children[action].prior = float(policy[action])

        for _ in range(self.simulations):

            node = root
            path = [node]

            while node.children:

                action, node = self._select(node)
                path.append(node)

            value = self._evaluate(node.state)

            self._backpropagate(path, value)

        best_action = self._best_action(root)

        heatmap = self._visit_heatmap(root)

        logger.info(f"MCTS selected action {best_action}")

        return best_action, heatmap, root


    def _select(self, node):

        best_score = -1e9

        for action, child in node.children.items():

            ucb = child.value + 1.4 * child.prior * \
                math.sqrt(node.visits + 1) / (child.visits + 1)

            if ucb > best_score:

                best_score = ucb
                best_action = action
                best_child = child

        return best_action, best_child


    def _evaluate(self, state):

        _, value = self.model.predict(state)

        return value


    def _valid_moves(self, board):

        board = np.array(board).reshape(3, 3)
        moves = []

        for row in range(3):
            for col in range(3):
                if board[row][col] == 0:
                    moves.append(row * 3 + col)

        return moves


    def _backpropagate(self, path, value):

        for node in reversed(path):

            node.visits += 1
            node.value_sum += value


    def _best_action(self, root):

        visits = {a: c.visits for a, c in root.children.items()}

        return max(visits, key=visits.get)


    def _visit_heatmap(self, root):

        heatmap = np.zeros(9)

        for action, child in root.children.items():

            heatmap[action] = child.visits

        total = heatmap.sum()

        if total > 0:
            heatmap /= total

        return heatmap.tolist()
