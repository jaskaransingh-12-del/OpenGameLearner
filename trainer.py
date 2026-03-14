import torch
import numpy as np
import logging
import os
import sys
import time

# ----------------------------------------
# Fix Python import path
# ----------------------------------------

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from neural_network.model import AlphaZeroNet


# ----------------------------------------
# Logging
# ----------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("OpenGameLearner.Trainer")


# ----------------------------------------
# Trainer
# ----------------------------------------

class Trainer:

    def __init__(self):

        logger.info("Initializing trainer...")

        self.model = AlphaZeroNet()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=0.001
        )

        self.steps = 0


    # ----------------------------------------
    # Dummy data generator
    # ----------------------------------------

    def generate_data(self, batch_size=64):

        boards = []
        policies = []
        values = []

        for _ in range(batch_size):

            board = np.random.randint(-1, 2, (3,3))

            policy = np.random.dirichlet(np.ones(9))

            value = np.random.uniform(-1,1)

            boards.append(board)
            policies.append(policy)
            values.append(value)

        return boards, policies, values


    # ----------------------------------------
    # Encode board -> 3 channels
    # ----------------------------------------

    def encode(self, boards):

        boards = np.array(boards)

        player = (boards == 1).astype(np.float32)
        opponent = (boards == -1).astype(np.float32)
        empty = (boards == 0).astype(np.float32)

        encoded = np.stack([player, opponent, empty], axis=1)

        return torch.tensor(encoded).float()


    # ----------------------------------------
    # Single training step
    # ----------------------------------------

    def train_step(self):

        boards, policies, values = self.generate_data()

        states = self.encode(boards)

        policies = torch.tensor(np.array(policies)).float()
        values = torch.tensor(np.array(values)).float()

        pred_policy, pred_value = self.model(states)

        policy_loss = -torch.mean(
            policies * torch.log(pred_policy + 1e-8)
        )

        value_loss = torch.mean(
            (values - pred_value.squeeze()) ** 2
        )

        loss = policy_loss + value_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()


    # ----------------------------------------
    # Training loop
    # ----------------------------------------

    def train(self, iterations=500):

        logger.info("Training started...")

        start = time.time()

        for i in range(iterations):

            loss = self.train_step()

            self.steps += 1

            if i % 50 == 0:

                logger.info(
                    f"Step {self.steps} | Loss {loss:.4f}"
                )

        duration = time.time() - start

        logger.info(
            f"Training finished in {duration:.2f}s"
        )

        # ----------------------------------------
        # SAVE MODEL (ABSOLUTE PATH)
        # ----------------------------------------

        model_path = os.path.join(PROJECT_ROOT, "model.pth")

        torch.save(self.model.state_dict(), model_path)

        logger.info(f"Model saved at: {model_path}")


# ----------------------------------------
# Run trainer
# ----------------------------------------

if __name__ == "__main__":

    trainer = Trainer()

    trainer.train()