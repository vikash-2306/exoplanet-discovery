---
name: plotly
description: Plotly visualization specialist for creating interactive, publication-quality charts.
---

# Plotly

Python graphing library for creating interactive, publication-quality visualizations with 40+ chart types.

## Quick Start

Install Plotly:
```
uv pip install plotly
```

Basic usage with Plotly Express (high-level API):
```python
import plotly.express as px
import pandas as pd
```

## Best Practices

- Use Plotly.js via CDN in frontend HTML templates for lightweight chart rendering
- Structure chart data as JSON-serializable objects for API consumption
- Use consistent color schemes across related charts (e.g., Confirmed vs False Positive vs Candidate)
- Include axis labels and titles for accessibility
- For histograms, use appropriate bin sizes to show distribution shape clearly
