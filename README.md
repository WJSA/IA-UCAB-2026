# IA-UCAB-2026 — Machine Learning course

Coursework and projects for the **Artificial Intelligence: Machine Learning** course at
Universidad Católica Andrés Bello (UCAB), Caracas — March–July 2026. Covers classical ML,
neural networks, NLP with RNNs, sequence-to-sequence models and reinforcement learning.

Built with **Python** · scikit-learn · TensorFlow/Keras · PyTorch · NumPy / pandas · gRPC · Docker

> Team project with Eduardo Rojas. Labs and projects were done as a pair; see each item's
> notebook/report for authorship.

---

## Featured work

### 🎮 Connect6 game-playing agent — [`proy-2/`](proy-2/)
An agent that plays Connect6 on a gRPC arena. Core algorithm is **Monte Carlo Tree Search
(UCB1)** where the playout policy is **not random**: moves are suggested by a small
**convolutional neural network trained with self-play reinforcement learning (REINFORCE)**,
combined with hand-written Connect6 heuristics (openings, win/block detection). Includes a
gRPC client with reconnection, unit tests (pytest) and a Docker setup.
`MCTS · PyTorch · gRPC · Docker · NumPy`

### 📖 Character-level text generator (RNN) — [`lab-8/`](lab-8/)
A recurrent neural network trained character-by-character on the full text of *Crime and
Punishment* to generate new text in the author's style.
`RNN · Keras · NLP`

### 📅 Date translator (seq2seq) — [`lab-9/`](lab-9/)
An **encoder–decoder (sequence-to-sequence)** model that converts dates written in varied
human formats into a normalized standard format.
`Encoder–Decoder · Keras`

---

## All contents

| Folder | Topic | Techniques / stack |
|---|---|---|
| `lab-1/` | Python fundamentals | sets, string/sequence processing, CLI scripts |
| `lab-2/` | Binary & multi-label classifiers (MNIST) | scikit-learn |
| `lab-3/` | Regression (sales, Bitcoin price, polynomial fit) | Linear & polynomial regression, scikit-learn |
| `lab-4/` | Drug–drug interaction predictor | Keras neural network, precision/recall/F1/AUC |
| `lab-5/` | Deep neural network training | Keras, normalization, one-hot, AUC |
| `lab-8/` | Text generation | character-level RNN (Keras) |
| `lab-9/` | Date translation | seq2seq encoder–decoder (Keras) |
| `proy-1/` | **PIMES** — drug side-effect prediction | MLP classifier, cross-validation, ROC/AUC |
| `proy-2/` | **Connect6 agent** | MCTS + RL policy network (see above) |

---

## Running the code

Most labs are Jupyter notebooks (`.ipynb`); open them in VS Code or Jupyter and run the
cells in order. Create a virtual environment and install the usual stack
(`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `tensorflow`/`tf-keras`). Individual
folders that need extra setup (e.g. `proy-2/`, which ships a `requirements.txt` and a
Docker setup) include their own instructions.

---

## Credits

Course projects by **William Serrano** and **Eduardo Rojas**, UCAB — Artificial
Intelligence: Machine Learning, 2026.
