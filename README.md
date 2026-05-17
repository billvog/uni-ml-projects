# ML Projects 🤖🤓

This repository contains two machine learning programs for my university class:

- `project_1.py`: Clusters student performance data (UCI Student Performance dataset) with K-Means, shows cluster statistics/plots, and finds similar students.
- `project_2.py`: Includes two AI programs: a fuzzy-logic airplane speed controller and a Particle Swarm Optimization (PSO) solver for the knapsack problem.

## Run with uv

```bash
uv sync # downloads dependencies
uv run python project_1.py
uv run python project_2.py
```

> [!IMPORTANT]
> `project_1.py` expects `data/student-mat.csv` (from the UCI Student Performance dataset), includes instructions and download link in the code comments.
