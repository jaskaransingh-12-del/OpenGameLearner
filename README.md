# OpenGameLearner

OpenGameLearner is a Python game-AI project that trains and serves simple game-playing agents with a Flask frontend. The current demo focuses on Tic-Tac-Toe with a neural network and Monte Carlo Tree Search (MCTS), plus a lightweight Snake page for future expansion.

## Features

- Tic-Tac-Toe against an AI-backed opponent
- PyTorch policy/value network
- MCTS search for move selection
- AI evaluation, heatmap, and top-move explanations in the UI
- Training code for improving the model

## Project structure

```text
OpenGameLearner/
|- ai/                 # Search and self-play logic
|- environments/       # Game environments
|- neural_network/     # PyTorch models
|- training/           # Training loop
|- ui/                 # Flask app, templates, styles
|- tests/              # Test area
|- requirements.txt
|- model.pth           # Trained checkpoint
```

## Run locally

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
python ui/app.py
```

4. Open [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Publish to GitHub

If you want to turn this folder into a GitHub project, run these commands in this directory after installing Git:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

## AI elements added

The Tic-Tac-Toe page is set up to show:

- live AI board evaluation
- search heatmap
- top candidate moves
- game result/status messaging

That makes the project easier to demo, explain, and share on GitHub.
