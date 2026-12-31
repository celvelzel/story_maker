# StoryWeaver

**English · [中文](README_zh.md)**　 [Offline demo](#offline-demo) · [Play a story](#play-a-story) · [Documentation](#documentation)

**Choose your next move or write one of your own. Follow the story, then explore the relationships between characters to see who holds the clues.**

The gatekeeper offers you a silver key. Turn it, inspect the markings on the gate, or ask her a question the game never suggested. *What have you locked inside?*

StoryWeaver is a single-player text adventure you run locally. Developers can also run a separate agent demo to see how a change to the story world gets proposed, approved and recorded. The two experiences have separate state.

[![CI](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml/badge.svg)](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Offline demo

Ready to [play a story](#play-a-story)? Skip ahead. To inspect the agent first, use a clean Python 3.11 virtual environment at the repository root. Installation needs network access. The demo itself needs no API key, database server or running web app.

```bash
python -m pip install -r requirements-api.txt
python scripts/demo/run_agent_demo.py
```

The script runs two preset turns in your terminal, prints a summary and exits. It approves the proposal to add Aurelia, the gatekeeper, advancing the world from version 0 to 1. When it resends the same turn, `same_run_id: True` shows that the original result was reused.

![The demo waits for approval, updates the world, replays a turn and reads its trace](docs/assets/readme/agent.png)

*Excerpts from a scripted run, arranged in two columns. The script deliberately reuses a request key with a different message, so `409 idempotency_conflict` is expected.*

## Play a story

The game needs a model service to generate scenes. Use Python 3.11 and the [configuration template](config/.env.example) to prepare a root `.env` with `MIMO_API_KEY`, `MIMO_BASE_URL` and `MIMO_MODEL` from the same provider. If you already have settings, check the [model selection rules](docs/design/model-and-configuration-contract.md) before changing them.

In a virtual environment at the repository root, install the game dependencies and start Streamlit. The first install includes large packages such as PyTorch.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

Open [StoryWeaver](http://127.0.0.1:7860), enter a genre such as `fantasy` and select **Start New Game**.

### Take a path of your own

Pick a move under **Branch Options** or type your own action at the bottom. When something howls behind the gate, try “I hide the key and howl back.” Toggle **Fold history by turn** to revisit earlier choices.

![A conversation with three branches and a free-text action field below them](docs/assets/readme/play.png)

*Streamlit screenshot with a fictional conversation and sample choices.*

### Follow a clue through the graph

Open **Story World Knowledge Graph** in the sidebar. Select Aurelia to see her location, possessions and enemies. Move the timeline back to see which characters and clues had appeared by an earlier turn.

![Aurelia selected with links to the Moon Gate, the Silver Key and the Reef Wolf](docs/assets/readme/graph.png)

*The graph viewer shown at full width with synthetic data. Extracted relationships may miss or misinterpret details in the story.*

## How it works

```text
Game   Action → next scene → updated graph and local save
API    Request → agent tools → proposed change → approval → version check and write
```

The game continues the story from your action. The separate FastAPI service can search published lore and records tool calls and the reason each run ended. Reads can proceed directly. A proposed world change requires approval and is refused if the world version has changed.

## Saves, privacy and retries

- **Resume a story** from the sidebar’s **Save / Load** section. Saves default to `saves/`. **Download Full Story** exports a text transcript. API sessions use memory by default and disappear on restart.
- **Model calls** can send actions and story text to the configured provider even when the interface runs locally. **Run Evaluation** computes local metrics and calls a model for scoring. Charges may apply. Keep credentials and private saves out of Git.
- **Retry a turn** with the same `Idempotency-Key`. The API returns `202` while that turn is running. If it returns `turn_outcome_unknown`, inspect the run before starting another attempt. The service will not retry automatically.

## Offline checks

With the API dependencies installed, check architecture boundaries and agent behaviour. The second command regenerates the evaluation report. Scripted scenarios test runtime decisions and cannot measure story quality.

```bash
python -m pytest tests/architecture -q
python -m tests.evaluation.agent_behaviour_runner
```

## Documentation

| Goal | Where to start |
| --- | --- |
| Set up the game | [Windows](docs/guides/deployment-windows.md) · [macOS](docs/guides/deployment-macos.md) · [Graph viewer](docs/design/kg-visualization.md) |
| Run the API | [Swagger, live models, SQLite and Docker Compose](docs/guides/local-api.md) · [Endpoints, events and budgets](docs/api/platform-contract.md) |
| Understand the agent | [Architecture](docs/design/agent-platform-architecture.md) · [Write permissions](docs/design/world-contract-and-tool-boundaries.md) · [Tool budgets](docs/design/tool-budget-by-risk-level.md) · [Read deduplication](docs/design/tool-read-deduplication-and-local-consistency.md) |
| Diagnose data issues | [Turn retries](docs/design/turn-idempotency-contract.md) · [Migrations](docs/design/persistence-schema-contract.md) · [Lore and retrieval](docs/design/lore-publication-contract.md) |
| Review evaluations | [Scripted behaviour](docs/reports/evaluation/agent-runtime-evaluation.md) · [Live models](docs/reports/evaluation/live-model-smoke.zh.md) · [Prompt experiment](docs/reports/evaluation/prompt-experiment.md) · [Evaluation guide](tests/evaluation/README.md) |
| Contribute | [Docs index](docs/README.md) · [Project overview](docs/project/current-state.zh.md) · [CI](.github/workflows/ci.yml) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE) |
