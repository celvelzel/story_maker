# StoryWeaver

**English · [中文](README_zh.md)**　 [Play a story](#play-a-story) · [Offline demo](#offline-demo) · [Documentation](#documentation)

**Play a solo text adventure and watch the AI build a map of the people, places and clues you encounter.**

Aurelia turns a silver key toward the Moon Gate. Do you examine the inscriptions, follow the howling or ask her what happened the last time the gate opened? Write your own move, then check which connections appeared that turn.

The game runs on your computer and needs a model service to write each scene. To explore how an agent proposes and records a change without a model key, try the [offline demo](#offline-demo).

[![CI](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml/badge.svg)](https://github.com/celvelzel/story_maker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Play a story

Use Python 3.11 and the [configuration template](config/.env.example) to prepare a root `.env` with `MIMO_API_KEY`, `MIMO_BASE_URL` and `MIMO_MODEL` from the same provider. If you already have settings, check the [model selection rules](docs/design/model-and-configuration-contract.md) before changing them.

In a virtual environment at the repository root, install the game dependencies and start Streamlit. The first install includes large packages such as PyTorch.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 7860
```

Open [StoryWeaver](http://127.0.0.1:7860), enter a genre such as `fantasy` and select **Start New Game**.

![The genre field and Start New Game button on the opening screen](docs/assets/readme/opening.png)

*Opening screen with the example genre fantasy.*

### Take a path of your own

Under **Branch options**, pick a suggestion or write your own action in the field below it. Try “I hide the key and howl back.” Use **Fold history by turn** to compare an earlier decision with its consequences.

![The story and three choices above the action field, with the world graph alongside](docs/assets/readme/play.png)

*Fictional Moon Gate session. On narrow screens the graph follows the action field.*

### Follow a clue through the graph

Select **Aurelia** in **世界谱系** to see what she holds. Choose **T0** and then **T1** below the graph. The Silver Key appears at T1, along with the link to its owner. Selecting a turn changes the view and leaves your game in place.

![The T1 timeline lists the Silver Key, Briar Wolf and Blood Moon and their new connections](docs/assets/readme/graph.png)

*Synthetic graph. The timeline uses recorded creation times, latest mentions and confirmations, and status history. It cannot reconstruct every past state. Check the story if a connection looks wrong.*

### Resume or export a story

Open **Save / Load** in the sidebar, choose a snapshot and click **Load Selected Save**. **Download Full Story** gives you a text transcript. To try a different genre, use **New Game**. You can return with **Resume Current Game** before starting the next story.

![The sidebar with the Moon Gate snapshot selected and the story download button](docs/assets/readme/save.png)

*Fictional save slot. The exported text is for reading and cannot restore a game.*

## Offline demo

This separate terminal demo does not share game saves. Use a clean Python 3.11 virtual environment at the repository root. Installation needs network access. The demo itself needs no API key, database server or running web app.

```bash
python -m pip install -r requirements-api.txt
python scripts/demo/run_agent_demo.py
```

The script runs two preset turns in your terminal, prints a summary and exits. It approves the proposal to add Aurelia, the gatekeeper, advancing the world from version 0 to 1. When it resends the same turn, `same_run_id: True` shows that the original result was reused.

![The demo waits for approval, updates the world, replays a turn and reads its trace](docs/assets/readme/agent.png)

*Excerpts from a scripted run, arranged in two columns. The script deliberately reuses a request key with a different message, so `409 idempotency_conflict` is expected.*

## How it works

```text
Game   Action → next scene → updated graph and local save
API    Request → agent tools → proposed change → approval → version check and write
```

The game continues the story from your action. The separate FastAPI service can search published lore and records tool calls and the reason each run ended. Reads can proceed directly. A proposed world change requires approval and is refused if the world version has changed.

## Saves, privacy and retries

- **Storage** — Game saves default to `saves/`. API sessions use memory by default and disappear on restart.
- **Model calls** can send actions and story text to the configured provider even when the interface runs locally. **Run Evaluation** computes local metrics and calls a model for scoring. Charges may apply. Keep credentials and private saves out of Git.
- **Retry a turn** with the same `Idempotency-Key`. The API returns `202` while that turn is running. If it returns `turn_outcome_unknown`, inspect the run before starting another attempt. The service will not retry automatically.

## Offline checks

With the game dependencies installed, test the interface, graph and save handling using synthetic data.

```bash
python -m pytest tests/ui tests/kg tests/test_state_manager.py -q
```

With the API dependencies installed, check architecture boundaries and agent behaviour. The second command regenerates the evaluation report. Scripted scenarios test runtime decisions and cannot measure story quality.

```bash
python -m pytest tests/architecture -q
python -m tests.evaluation.agent_behaviour_runner
```

## Documentation

| Goal | Where to start |
| --- | --- |
| Set up the game | [Windows](docs/guides/deployment-windows.md) · [macOS](docs/guides/deployment-macos.md) · [Graph viewer](docs/design/kg-visualization.md) |
| Understand the interface | [Player goals](PRODUCT.md) · [Visual design](DESIGN.md) |
| Run the API | [Swagger, live models, SQLite and Docker Compose](docs/guides/local-api.md) · [Endpoints, events and budgets](docs/api/platform-contract.md) |
| Understand the agent | [Architecture](docs/design/agent-platform-architecture.md) · [Write permissions](docs/design/world-contract-and-tool-boundaries.md) · [Tool budgets](docs/design/tool-budget-by-risk-level.md) · [Read deduplication](docs/design/tool-read-deduplication-and-local-consistency.md) |
| Diagnose data issues | [Turn retries](docs/design/turn-idempotency-contract.md) · [Migrations](docs/design/persistence-schema-contract.md) · [Lore and retrieval](docs/design/lore-publication-contract.md) |
| Review evaluations | [Scripted behaviour](docs/reports/evaluation/agent-runtime-evaluation.md) · [Live models](docs/reports/evaluation/live-model-smoke.zh.md) · [Prompt experiment](docs/reports/evaluation/prompt-experiment.md) · [Evaluation guide](tests/evaluation/README.md) |
| Contribute | [Docs index](docs/README.md) · [Project overview](docs/project/current-state.zh.md) · [CI](.github/workflows/ci.yml) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE) |
