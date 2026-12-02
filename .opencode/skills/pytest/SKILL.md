---
name: pytest
description: Pytest QA specialist for writing test fixtures, parameterization, and assertions.
---

# pytest

pytest collects functions named `test_*` in files named `test_*.py` (or `*_test.py`), runs them, and rewrites plain assert statements so a failure shows both sides of the comparison. Fixtures provide setup and teardown, parametrize runs one test over many inputs, and plugins add async support, coverage, mocking and parallel runs.

## Best Practices

### Fixtures

- Use `@pytest.fixture` for shared setup/teardown logic (e.g., loading data, creating model instances)
- Scope fixtures appropriately (`function`, `class`, `module`, `session`) to avoid redundant work
- Use fixtures to inject dependencies into test functions

### Parameterization

- Use `@pytest.mark.parametrize` to run the same test logic over multiple inputs
- Parameterize edge cases (e.g., empty dataframes, boundary AUC values)

### Assertions

- Use plain `assert` statements; pytest rewrites them for better failure output
- Assert ranges rather than exact values for stochastic outputs (e.g., `assert auc > 0.95`)
- Combine multiple related assertions where appropriate

### Test Organization

- Name test files `test_*.py` and test functions `test_*`
- Group related tests in classes when they share fixtures
- Keep tests independent and isolated
