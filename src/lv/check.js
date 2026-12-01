(() => {
  const D = JSON.parse(document.getElementById("lv-check").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const colors = { every: "--muted", med_lstm_a: "--pink", med_rv20: "--green", med_gjr: "--yellow",
    simple_lstm_a: "--violet" };
  const shown = ["every", "med_lstm_a", "med_rv20"];
  function draw() {
    const traces = Object.keys(D.net).map((k) => {
      let s = 0;
      const run = D.net[k].map((v) => (s += v));
      return { x: D.months, y: run, customdata: D.net[k], mode: "lines", name: D.names[k],
        visible: shown.includes(k) ? true : "legendonly",
        line: { color: css(colors[k]), width: k === "med_lstm_a" ? 2.6 : 1.6,
          dash: k === "every" ? "dash" : "solid" },
        hovertemplate: "%{y:.2f}% (month %{customdata:.2f}%)<extra>" + D.names[k] + "</extra>" };
    });
    Plotly.react("c-check", traces, {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 70 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"),
      font: { color: css("--text-2"), size: 12 },
      xaxis: { title: "Month of the sale", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Running sum, % of forward", gridcolor: css("--grid"),
        zerolinecolor: css("--muted") },
      legend: { orientation: "h", y: narrow() ? -0.35 : -0.25, yanchor: "top" },
      hovermode: "x unified",
    }, { displaylogo: false, responsive: true });
  }
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
