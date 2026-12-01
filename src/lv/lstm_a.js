(() => {
  const D = JSON.parse(document.getElementById("lv-lstm-a").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const pick = document.getElementById("la-pick");
  const colors = { rv20: "--accent-2", har: "--yellow", gjr: "--green", vix: "--violet", iv30: "--accent", iv30_raw: "--muted" };
  function draw() {
    const c = pick.value, name = pick.selectedOptions[0].textContent;
    const tr = (y, nm, color, w) => ({ x: D.dates, y, mode: "lines", name: nm, line: { color, width: w },
      hovertemplate: "%{y:.1f}% a year<extra>" + nm + "</extra>" });
    Plotly.react("c-lstm-a", [
      tr(D.rv21, "Realised, next 21 days", css("--text"), 2.4),
      tr(D[c], name, css(colors[c]), 1.2),
      tr(D.lstm_a, "LSTM A", css("--pink"), 1.6),
    ], {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 100 : 60 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "x unified",
      xaxis: { title: "Date of the forecast", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Volatility, % a year", gridcolor: css("--grid"), rangemode: "tozero" },
      legend: { orientation: "h", y: narrow() ? -0.4 : -0.28, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  pick.addEventListener("change", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
