(() => {
  const D = JSON.parse(document.getElementById("lv-verdict").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const colors = { vs_every: "--pink", vs_rv20: "--green" };
  function draw() {
    const traces = Object.keys(D.gaps).map((k) => {
      const run = D.gaps[k].running;
      return { x: D.months, y: run, mode: "lines", name: D.names[k],
        line: { color: css(colors[k]), width: 2.4 },
        hovertemplate: "%{y:.2f}%<extra>" + D.names[k] + "</extra>" };
    });
    Plotly.react("c-verdict", traces, {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 70 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
      font: { color: css("--text-2"), size: 12 },
      shapes: [{ type: "rect", xref: "x", yref: "paper", x0: D.zone[0], x1: D.zone[1], y0: 0, y1: 1,
        fillcolor: css("--muted"), opacity: 0.12, line: { width: 0 }, layer: "below" }],
      annotations: [{ x: D.zone[0], xref: "x", y: 0, yref: "paper", yanchor: "bottom",
        xanchor: "left", text: "once-only check", showarrow: false,
        font: { color: css("--muted"), size: 11 } }],
      xaxis: { title: "Month of the sale", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Running gap, % of forward", gridcolor: css("--grid"),
        zerolinecolor: css("--muted") },
      legend: { orientation: "h", y: narrow() ? -0.35 : -0.25, yanchor: "top" },
      hovermode: "x unified",
    }, { displaylogo: false, responsive: true });
  }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
