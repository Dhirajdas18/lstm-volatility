(() => {
  const D = JSON.parse(document.getElementById("lv-pricing").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const pick = document.getElementById("pr-pick");
  const colors = { gjr: "--green", iv30: "--accent", lstm_a: "--violet" };
  function draw() {
    const c = pick.value, name = pick.selectedOptions[0].textContent;
    const tr = (y, nm, color, w) => ({ x: D.months, y, mode: "lines", name: nm, line: { color, width: w },
      hovertemplate: "%{y:.2f}% of the forward price<extra>" + nm + "</extra>" });
    Plotly.react("c-pricing", [
      tr(D.fair, "Fair price", css("--text"), 2.4),
      tr(D.market, "Market price", css("--red"), 1.6),
      tr(D[c], name, css(colors[c]), 1.2),
    ], {
      margin: { l: 56, r: 16, t: 8, b: narrow() ? 100 : 60 },
      paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
      hovermode: "x unified",
      xaxis: { title: "Month of the sale", gridcolor: css("--grid"), zeroline: false },
      yaxis: { title: "Call plus put, % of forward price", gridcolor: css("--grid"), rangemode: "tozero" },
      legend: { orientation: "h", y: narrow() ? -0.4 : -0.28, yanchor: "top" },
    }, { displaylogo: false, responsive: true });
  }
  pick.addEventListener("change", draw);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
  draw();
})();
