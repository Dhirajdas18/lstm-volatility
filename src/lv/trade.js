(() => {
  const D = JSON.parse(document.getElementById("lv-trade").textContent);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const narrow = () => matchMedia("(max-width: 600px)").matches;
  const pick = document.getElementById("tr-pick");
  const colors = { every: "--muted", med_lstm_a: "--pink", med_lstm_b: "--accent", med_rv20: "--green",
    med_gjr: "--yellow", simple_lstm_a: "--violet", simple_lstm_b: "--accent-2", dhs07: "--red" };
  const fcolors = { lstm_a: "--pink", lstm_b: "--accent", rv20: "--green", gjr: "--yellow" };
  const shown = ["every", "med_lstm_a", "med_lstm_b", "med_rv20"];
  const layout = (xt, yt, extra) => ({
    margin: { l: 56, r: 16, t: 8, b: narrow() ? 120 : 70 },
    paper_bgcolor: css("--surface"), plot_bgcolor: css("--surface"), font: { color: css("--text-2"), size: 12 },
    xaxis: { title: xt, gridcolor: css("--grid"), zeroline: false },
    yaxis: { title: yt, gridcolor: css("--grid"), zerolinecolor: css("--muted") },
    legend: { orientation: "h", y: narrow() ? -0.35 : -0.25, yanchor: "top" }, ...extra,
  });
  function drawSum() {
    const traces = Object.keys(D.net).map((k) => {
      let s = 0;
      const run = D.net[k].map((v) => (s += v));
      return { x: D.months, y: run, customdata: D.net[k], mode: "lines", name: D.names[k],
        visible: shown.includes(k) ? true : "legendonly",
        line: { color: css(colors[k]), width: k === "med_" + D.chosen ? 2.6 : 1.6 },
        hovertemplate: "%{y:.2f}% (month %{customdata:.2f}%)<extra>" + D.names[k] + "</extra>" };
    });
    Plotly.react("c-trade", traces,
      layout("Month of the sale", "Running sum, % of forward", { hovermode: "x unified" }),
      { displaylogo: false, responsive: true });
  }
  function drawRatio() {
    const f = pick.value, name = pick.selectedOptions[0].textContent;
    const r = D.ratio[f], m = D.median[f], pnl = D.net["med_" + f];
    const g = D.series.signal[f];
    const info = D.months.map((_, i) => [m[i], g[i] > 0 ? "sold" : "not sold", pnl[i]]);
    const sold = D.months.map((_, i) => i).filter((i) => g[i] > 0);
    Plotly.react("c-trade-ratio", [
      { x: D.months, y: r, customdata: info, mode: "lines", name: "Implied ÷ " + name,
        line: { color: css(fcolors[f]), width: 1.8 },
        hovertemplate: "%{x|%b %Y}: ratio %{y:.3f}, median %{customdata[0]:.3f}: %{customdata[1]}<br>"
          + "Profit %{customdata[2]:.2f}% of forward<extra></extra>" },
      { x: D.months, y: m, mode: "lines", name: "Its median so far", hoverinfo: "skip",
        line: { color: css("--text"), width: 1.2, dash: "dash" } },
      { x: sold.map((i) => D.months[i]), y: sold.map((i) => r[i]), mode: "markers", name: "Sold that month",
        hoverinfo: "skip", marker: { color: css("--text"), size: 7 } },
    ], layout("Month of the sale", "Implied volatility ÷ forecast", { hovermode: "closest" }),
    { displaylogo: false, responsive: true });
  }
  pick.addEventListener("change", drawRatio);
  const redraw = () => { drawSum(); drawRatio(); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  redraw();
})();
