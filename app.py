import logging
import os
import sys
from threading import Lock

import torch
from flask import Flask, jsonify, render_template, request


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from ai.mcts import MonteCarloTreeSearch
from environments.tictactoe import TicTacToe
from neural_network.model import AlphaZeroNet


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s:%(name)s:%(message)s",
)

logger = logging.getLogger("OpenGameLearner.Server")

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)

logger.info("Initializing model...")

model = AlphaZeroNet()
model_path = os.path.join(PROJECT_ROOT, "model.pth")

if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    logger.info("AI model loaded successfully")
else:
    logger.warning("model.pth not found - AI will run with random weights")

mcts = MonteCarloTreeSearch(model, simulations=200)
env = TicTacToe()
board_lock = Lock()


def build_top_moves(heatmap, policy):
    ranked = sorted(
        range(len(heatmap)),
        key=lambda idx: (heatmap[idx], policy[idx]),
        reverse=True,
    )

    top_moves = []

    for action in ranked[:3]:
        row, col = divmod(action, 3)
        top_moves.append(
            {
                "action": int(action),
                "row": int(row),
                "col": int(col),
                "visit_score": round(float(heatmap[action]), 4),
                "policy_score": round(float(policy[action]), 4),
            }
        )

    return top_moves


def verdict_from_value(value):
    if value >= 0.35:
        return "AI is in a strong position."
    if value <= -0.35:
        return "Player is in a strong position."
    return "The position is close."


def status_from_winner(winner):
    if winner == 1:
        return "You win."
    if winner == -1:
        return "AI wins."
    if winner == 0:
        return "Draw."
    return "Your turn."


@app.route("/")
def home():
    logger.info("Home page opened")
    creator_name = os.environ.get("OGL_CREATOR_NAME") or os.environ.get("USERNAME") or "Your Name"
    creator_role = os.environ.get("OGL_CREATOR_ROLE", "AI Game Developer")
    creator_blurb = os.environ.get(
        "OGL_CREATOR_BLURB",
        "Building interactive game AI demos with neural networks, search, and polished interfaces.",
    )
    return render_template(
        "home.html",
        creator_name=creator_name,
        creator_role=creator_role,
        creator_blurb=creator_blurb,
    )


@app.route("/tictactoe")
def tictactoe():
    logger.info("TicTacToe page opened")
    return render_template("tictactoe.html")


@app.route("/snake")
def snake():
    logger.info("Snake page opened")
    return render_template("snake.html")


@app.route("/move", methods=["POST"])
def move():
    data = request.json

    if not data:
        return jsonify({"error": "No move received"}), 400

    if "action" in data:
        action = int(data["action"])
    elif "i" in data and "j" in data:
        action = int(data["i"]) * 3 + int(data["j"])
    else:
        return jsonify({"error": "Invalid move format"}), 400

    logger.info("Player move received: %s", action)

    with board_lock:
        valid = env.play(action, 1)

        if not valid:
            return jsonify({"error": "Invalid move"}), 400

        winner = env.winner()

        if winner is not None:
            policy, value = model.predict(env.board)
            heatmap = [0.0] * 9
            top_moves = build_top_moves(heatmap, policy)

            return jsonify(
                {
                    "ai_move": None,
                    "policy": policy.tolist(),
                    "value": float(value),
                    "heatmap": heatmap,
                    "board": env.board.tolist(),
                    "winner": winner,
                    "status": status_from_winner(winner),
                    "verdict": verdict_from_value(value),
                    "top_moves": top_moves,
                }
            )

        logger.info("AI thinking with MCTS...")

        ai_move, heatmap, _ = mcts.run(env.board.copy())

        if ai_move is not None:
            env.play(ai_move, -1)
            logger.info("AI move chosen: %s", ai_move)
        else:
            logger.info("No valid AI move available")

        policy, value = model.predict(env.board)
        winner = env.winner()
        top_moves = build_top_moves(heatmap, policy)

        return jsonify(
            {
                "ai_move": int(ai_move) if ai_move is not None else None,
                "policy": policy.tolist(),
                "value": float(value),
                "heatmap": heatmap,
                "board": env.board.tolist(),
                "winner": winner,
                "status": status_from_winner(winner),
                "verdict": verdict_from_value(value),
                "top_moves": top_moves,
            }
        )


@app.route("/reset", methods=["POST"])
def reset():
    with board_lock:
        env.reset()

    logger.info("Game reset")
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    logger.info("Starting OpenGameLearner server")
    app.run(debug=True)
