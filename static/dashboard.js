/**
 * Exoplanet Discovery Dashboard - Frontend logic.
 *
 * Fetches model results from /api/results and renders:
 *   1. Three metric cards (AUC, high-probability count, total candidates)
 *   2. Scatter plot: Planet Radius vs Orbital Period (colored by class)
 *   3. Histogram: Distribution of model probabilities for unconfirmed candidates
 */

const API_URL = "/api/results";

// Class color palette (consistent across the dashboard).
const COLORS = {
    Confirmed: "#22c55e",        // green
    "False Positive": "#ef4444", // red
    Candidate: "#f59e0b",        // amber
};

const DARK_LAYOUT = {
    paper_bgcolor: "#1e293b",
    plot_bgcolor: "#1e293b",
    font: { color: "#f8fafc", family: "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif" },
    margin: { t: 40, r: 40, b: 60, l: 70 },
    autosize: true,
};

/**
 * Update the three metric cards with the values from the API response.
 * @param {Object} data - The results JSON from /api/results
 */
function updateMetrics(data) {
    const metricsContainer = document.getElementById("metrics");
    metricsContainer.innerHTML = "";

    const cards = [
        {
            label: "AUC Score",
            value: data.auc != null ? data.auc.toFixed(4) : "—",
            sub: "Model ROC-AUC on validation set",
        },
        {
            label: "High-Probability Candidates (&gt;90%)",
            value: data.high_probability_count != null ? data.high_probability_count : "—",
            sub: `Threshold &gt; ${(data.threshold * 100 || 90).toFixed(0)}%`,
        },
        {
            label: "Total Candidates",
            value: data.total_candidates != null ? data.total_candidates : "—",
            sub: "Unconfirmed KOI candidates scored",
        },
    ];

    cards.forEach(({ label, value, sub }) => {
        const card = document.createElement("div");
        card.className = "metric-card";
        card.innerHTML = `
            <div class="metric-label">${label}</div>
            <div class="metric-value">${value}</div>
            <div class="metric-sub">${sub}</div>
        `;
        metricsContainer.appendChild(card);
    });
}

/**
 * Render the scatter plot of Planet Radius vs Orbital Period.
 * @param {Object} scatter - The scatter_plot object from the API
 */
function renderScatter(scatter) {
    const traces = [
        {
            x: (scatter.confirmed || []).map(p => p.period),
            y: (scatter.confirmed || []).map(p => p.radius),
            mode: "markers",
            name: "Confirmed",
            marker: { color: COLORS.Confirmed, size: 7, opacity: 0.85, line: { width: 0.5, color: "#0f172a" } },
        },
        {
            x: (scatter.false_positive || []).map(p => p.period),
            y: (scatter.false_positive || []).map(p => p.radius),
            mode: "markers",
            name: "False Positive",
            marker: { color: COLORS["False Positive"], size: 7, opacity: 0.85, line: { width: 0.5, color: "#0f172a" } },
        },
        {
            x: (scatter.candidates || []).map(p => p.period),
            y: (scatter.candidates || []).map(p => p.radius),
            mode: "markers",
            name: "Candidate",
            marker: { color: COLORS.Candidate, size: 7, opacity: 0.85, line: { width: 0.5, color: "#0f172a" } },
        },
    ];

    const layout = {
        ...DARK_LAYOUT,
        xaxis: {
            title: "Orbital Period (days)",
            type: "log",
            gridcolor: "#334155",
            zeroline: false,
        },
        yaxis: {
            title: "Planet Radius (Earth radii)",
            type: "log",
            gridcolor: "#334155",
            zeroline: false,
        },
        legend: {
            bgcolor: "rgba(0,0,0,0)",
            bordercolor: "#334155",
            x: 1,
            y: 1,
            xanchor: "right",
            yanchor: "top",
        },
        hovermode: "closest",
    };

    Plotly.newPlot("scatter-chart", traces, layout, { responsive: true, displaylogo: false });
}

/**
 * Render the histogram of model probabilities for unconfirmed candidates.
 * @param {number[]} probabilities - Array of predicted probabilities
 */
function renderHistogram(probabilities) {
    const layout = {
        ...DARK_LAYOUT,
        xaxis: {
            title: "Predicted Probability",
            range: [0, 1],
            gridcolor: "#334155",
            zeroline: false,
        },
        yaxis: {
            title: "Count",
            gridcolor: "#334155",
            zeroline: false,
        },
        bargap: 0.1,
    };

    const trace = {
        x: probabilities || [],
        type: "histogram",
        name: "Candidates",
        marker: { color: COLORS.Candidate, line: { width: 1, color: "#1e293b" } },
        nbinsx: 40,
        opacity: 0.9,
    };

    Plotly.newPlot("histogram-chart", [trace], layout, { responsive: true, displaylogo: false });
}

/**
 * Fetch results from the API and render the dashboard.
 */
async function loadResults() {
    try {
        const response = await fetch(API_URL);
        if (!response.ok) {
            throw new Error(`API responded with status ${response.status}`);
        }
        const data = await response.json();

        if (data.error) {
            throw new Error(data.error);
        }

        updateMetrics(data);
        renderScatter(data.scatter_plot || {});
        renderHistogram(data.candidate_probabilities || []);
    } catch (err) {
        console.error("Failed to load results:", err);
        const metricsContainer = document.getElementById("metrics");
        metricsContainer.innerHTML = `
            <div class="error">
                <p>Failed to load results from /api/results.</p>
                <p style="font-size:0.875rem; margin-top:0.5rem;">${err.message}</p>
            </div>
        `;
    }
}

// Kick off data loading when the page loads.
document.addEventListener("DOMContentLoaded", loadResults);
