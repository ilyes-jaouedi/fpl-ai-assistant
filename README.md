# FPL AI Assistant

An AI-powered Fantasy Premier League (FPL) chat agent that provides personalized analysis and recommendations. It uses a custom-trained XGBoost model for expected points (xP) predictions, linear programming for optimal transfer advice, and Google's Agent Development Kit (ADK) with Gemini 2.5 Pro as the reasoning backbone.

## Features

- **AI-Powered Chat Agent**: Interact in natural language to get FPL advice powered by Gemini 2.5 Pro.
- **Expected Points (xP) Prediction**: Custom XGBoost model trained on historical FPL data to predict player performance.
- **Squad Optimization**: Optimal transfer suggestions that maximize expected points within your budget and free transfer constraints.
- **Transfer Scenario Comparison**: Compare different transfer plans and see the projected net points gain for each.
- **Fixture Analysis**: NMF-based fixture difficulty analysis to identify favorable runs and rotation pairs.
- **Live Web Search**: Fetches up-to-date injury news, team form, and FPL news via Google Search.
- **Code Execution**: Sandboxed Python executor for custom calculations and data analysis on the fly.
- **Automated Team Fetching**: Retrieves your current squad, budget, and transfer history from the official FPL API.

## Project Structure

```
FPL/
├── .env                    # Environment variables (not committed)
├── .env.example            # Template for environment variables
├── pyproject.toml          # Project dependencies and metadata
├── train_model.py          # Script to train the XGBoost model
├── test_data.py            # Script to inspect live FPL API data
├── data/                   # CSV files for training and static game data
│   ├── fpl_training.csv
│   ├── fixtures.csv
│   ├── teams.csv
│   ├── cleaned_players.csv
│   └── player_idlist.csv
└── agent/                  # Agent package
    ├── agent.py            # Main agent definition and tool orchestration
    ├── runner.py           # CLI entry point for the chat agent
    ├── fpl_model.xgb       # Trained XGBoost model (generated, not committed)
    ├── model_features.json # Feature list for the model (generated, not committed)
    └── tools/              # Tool implementations
        ├── fpl_data.py         # Fetches live data from the FPL API
        ├── user_data.py        # Fetches your personal FPL team data
        ├── expected_points.py  # xP predictions using the XGBoost model
        ├── optimizer.py        # Linear programming squad optimizer (PuLP)
        ├── simulator.py        # Transfer scenario comparison
        ├── fixture_analyzer.py # NMF-based fixture difficulty analysis
        ├── search_agent.py     # Google Search sub-agent
        └── code_executor_agent.py  # Sandboxed Python executor sub-agent
```

## Setup

### Prerequisites

- Python 3.12+
- [Poetry](https://python-poetry.org/docs/) for dependency management
- A [Google Cloud](https://cloud.google.com/) project with the Gemini API (Vertex AI) enabled

### 1. Install Dependencies

```bash
poetry install
```

### 2. Configure Environment Variables

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Your Google Cloud project (for Vertex AI / Gemini access)
GOOGLE_CLOUD_PROJECT="your-gcp-project-id"
GOOGLE_CLOUD_LOCATION="global"
GOOGLE_GENAI_USE_VERTEXAI=TRUE

# Your FPL Manager ID — find it in your FPL profile URL:
# https://fantasy.premierleague.com/entry/YOUR_ID/history
FPL_MANAGER_ID="your-fpl-manager-id"
```

### 3. Authenticate with Google Cloud

```bash
gcloud auth application-default login
```

### 4. Train the Model

Before running the agent, you need to generate the XGBoost model:

```bash
poetry run python train_model.py
```

This will create `agent/fpl_model.xgb` and `agent/model_features.json`. The grid search may take several minutes.

## Usage

### Running the Agent

Start the interactive CLI chat agent:

```bash
poetry run python agent/runner.py
```

**Example prompts:**

- `"Can you suggest the best transfer for my team?"`
- `"Show me the top 10 midfielders by expected points."`
- `"What is better: changing Wan-Bissaka for Hartman, or changing Rogers for Eze?"`
- `"Analyze the upcoming fixtures for Arsenal."`
- `"Are there any injury concerns I should know about this week?"`

Type `exit` to end the session.

### Inspecting API Data

To explore the structure of data returned by the FPL API:

```bash
poetry run python test_data.py
```

## Tool Reference

| Tool | Description |
|------|-------------|
| `get_fpl_data` | Fetches live player, team, and fixture data from the FPL API |
| `get_my_fpl_team` | Retrieves your current squad, chip status, and transfer history |
| `predict_expected_points_hybrid` | Predicts xP using the XGBoost model + live FPL form data |
| `optimize_squad` | Suggests optimal transfers using linear programming (PuLP) |
| `compare_transfer_scenarios` | Compares two or more transfer plans by projected net gain |
| `get_fixture_analysis` | NMF-based fixture difficulty analysis with rotation suggestions |
| `fpl_search_agent` | Google Search sub-agent for live news and injury updates |
| `python_code_executor_agent` | Sandboxed Python executor for custom calculations |

## Fixture Analysis: How It Works

The fixture analyzer (`agent/tools/fixture_analyzer.py`) uses **Non-negative Matrix Factorization (NMF)** to find patterns in the fixture schedule:

1. **Difficulty Matrix**: Builds a `Teams × Gameweeks` matrix of normalized fixture difficulty scores.
2. **NMF Decomposition**: Factorizes the matrix into:
   - A **Team-Theme Matrix**: How strongly each team belongs to a fixture pattern (e.g., easy start, hard mid-season run).
   - A **Theme-Gameweek Matrix**: The difficulty profile for each pattern over the gameweek range.
3. **Output**: Identifies which teams have the best upcoming runs and suggests rotation pairs whose fixture themes complement each other.

## Retraining the Model

To retrain with the latest data or tune hyperparameters:

```bash
poetry run python train_model.py
```

The script runs a `GridSearchCV` over XGBoost hyperparameters and overwrites `agent/fpl_model.xgb` and `agent/model_features.json` with the best model found.
