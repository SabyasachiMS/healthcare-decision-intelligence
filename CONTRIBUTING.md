# Contributing to Healthcare Decision Intelligence (`hdi`)

Thank you for your interest in contributing to **Healthcare Decision Intelligence (`hdi`)**.

## Local Setup

Requires **Python 3.10+** (supports 3.10, 3.11, and 3.12 per `pyproject.toml`).

```bash
git clone https://github.com/SabyasachiMS/healthcare-decision-intelligence
cd healthcare-decision-intelligence
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

The package (`healthcare-decision-intelligence`) uses a `src/` layout exposing `hdi` (`hdi.mmm`, `hdi.targeting`, `hdi.surveillance`, `hdi.adoption`, `hdi.ranking`, `hdi.diffusion`). Core runtime dependencies (`numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`, `joblib`, `sympy`) and the `dev` extra (`pytest>=8.0`) are defined in `pyproject.toml`.

## Running Tests

`pyproject.toml` configures pytest with `testpaths = ["tests"]` and `pythonpath = ["src"]`. Run the test suite with:

```bash
pytest -v
```

## Pull Request & Issue Workflow

- **Issues:** Open a clear GitHub Issue describing the bug, feature request, or methodological question (include reproduction steps, Python version, and relevant module).
- **Branches & Pull Requests:** Fork the repository (or create a feature branch), make focused changes, and open a pull request with a clear summary of what changed and why.
- **Checks:** Ensure `pytest -v` passes locally before requesting review.
- **Data Privacy:** Do **not** commit protected health information (PHI), patient-level records, proprietary/client-level datasets, or confidential materials. Only synthetic data or publicly available, pseudonymized sources are permitted.

## License

By contributing, you agree that your contributions will be licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
