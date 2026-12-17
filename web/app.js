/* Retail demand forecasting: a like-for-like walk-forward, accuracy and bias side by side. */
(async () => {
  const { fmt, h } = P;
  let D;
  try { D = await P.load("data/retail.json"); } catch (e) { return P.fail(e); }
  P.route();
  document.getElementById("gen").textContent = "Data built " + D.generated;

  const MODELS = D.summary.map((m) => m.model);
  const S = Object.fromEntries(D.summary.map((m) => [m.model, m]));
  const XG = "XGBoost", NAIVE = "Seasonal naive", MA = "Moving average";
  const cut = 1 - S[XG].wape / S[NAIVE].wape;
  const SHADE = { [NAIVE]: "#5e5e66", [MA]: "#9a9aa3", Prophet: "#d6d6dc" };
  const color = (m) => (m === XG ? null : SHADE[m]);
  const date = (i) => D.calendar[Math.round(i)];
  const short = (d) => new Date(d + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
  const store = P.store({ sku: D.sku[0].code, model: XG });
  const byCode = Object.fromEntries(D.sku.map((s) => [s.code, s]));

  /* ---------- head ---------- */
  document.getElementById("finding").innerHTML = `Scored like for like, XGBoost cuts two-week forecast error by <b>${fmt.pct(cut, 0)}</b> against last week's sales, not the 87% the README reports. It buys that accuracy by <b>forecasting ${fmt.pct(-S[XG].bias, 0)} fewer units</b> than customers ordered, which a planner would feel as stock-outs.`;
  document.getElementById("meta").textContent = `UCI Online Retail II · a UK online gift wholesaler, ${D.from} to ${D.to} · ${D.nSkus} top SKUs, ${D.originDates.length} forecast dates, ${D.H} trading days ahead`;
  const ledger = document.getElementById("ledger");
  const L = (label, value, small, hit) => ledger.append(h("div", {}, h("dt", {}, label), h("dd", { class: hit ? "hit" : "" }, value), h("small", {}, small)));
  L("Error cut vs seasonal naive", "−" + fmt.pct(cut, 0), `WAPE ${S[NAIVE].wape.toFixed(2)} → ${S[XG].wape.toFixed(2)}`, true);
  L("Error cut vs moving average", "−" + fmt.pct(1 - S[XG].wape / S[MA].wape, 0), `the stronger simple baseline, WAPE ${S[MA].wape.toFixed(2)}`);
  L("XGBoost total vs actual", fmt.pct(1 + S[XG].bias, 0), `baselines land within ${fmt.pct(Math.max(...[NAIVE, MA].map((m) => Math.abs(S[m].bias))), 0)} of 100%`, true);
  L("Forecasts scored", fmt.int(D.nSkus * D.originDates.length * D.H), "SKU-days, each from data known at the time");

  /* ---------- filters ---------- */
  const fb = document.getElementById("filters");
  const setSku = P.select(fb, { label: "SKU", options: D.sku.map((s) => ({ value: s.code, label: `${s.name} · ${s.code}` })), value: store.get().sku, onChange: (v) => store.set({ sku: v }) });
  const status = h("div", { class: "fstatus" });
  fb.append(status);
  const setModel = P.seg(document.getElementById("f-model"), { all: null, options: MODELS.map((m) => ({ value: m, label: m })), value: XG, onChange: (v) => store.set({ model: v }) });

  /* ---------- forecast chart ---------- */
  // one wholesale spike can be 20x a normal day; cap the scale at the 97th percentile so the forecasts stay readable
  const cap = (s) => { const v = s.history.slice().sort((a, b) => a - b); return P.niceMax(Math.max(10, v[Math.floor(v.length * 0.97)] * 1.4), 4); };
  document.getElementById("lg-fc").innerHTML = `<span><i style="background:var(--paper-2)"></i>Units sold per trading day</span><span id="lg-fc-m"></span>`;
  P.line(document.getElementById("v-fc"), {
    height: 300, left: 52, xMin: 0, xMax: D.calendar.length - 1, yMin: 0, yMax: () => cap(byCode[store.get().sku]),
    xTicks: (W) => P.ticks(0, D.calendar.length - 1, Math.max(3, Math.floor(W / 120))).map(Math.round),
    xFmt: (v) => short(date(v)), yFmt: (v) => fmt.int(v), title: "Daily units sold and 14-day forecasts",
    span: [D.origins[0], D.calendar.length - 1], spanNeutral: true, spanLabel: "forecast period",
    series: () => {
      const st = store.get(), s = byCode[st.sku], top = cap(s);
      const fc = [];
      s.fc[st.model].forEach((path, j) => path.forEach((v, k) => fc.push({ x: D.origins[j] + 1 + k, y: v, gap: k === 0 })));
      return [
        { name: "Units sold", data: s.history.map((v, i) => ({ x: i, y: Math.min(v, top) })), color: "#a1a1aa" },
        { name: st.model + " forecast", data: fc, gap: true, hit: st.model === XG, color: color(st.model) && "#f4f4f5" },
      ];
    },
  });

  /* ---------- scoreboard ---------- */
  P.hbars(document.getElementById("v-score"), {
    labelW: 120, rowH: 40, valueW: 96, max: 1.6, refLine: 1, refLabel: "WAPE 1.0", valueLabel: "WAPE", title: "WAPE by model",
    data: () => {
      const st = store.get(), s = byCode[st.sku];
      return MODELS.map((m) => ({ label: m, value: s.wape[m], display: s.wape[m].toFixed(2), hit: m === XG,
        rows: [["This SKU", s.wape[m].toFixed(3)], ["All 20 SKUs", S[m].wape.toFixed(3)], ["Bias, all SKUs", fmt.pct(S[m].bias, 0)]] }))
        .sort((a, b) => a.value - b.value);
    },
  });

  /* ---------- bias by origin ---------- */
  const ratio = (m, j) => {
    let f = 0, a = 0;
    for (const s of D.sku) for (let k = 0; k < D.H; k++) { f += s.fc[m][j][k]; a += s.history[D.origins[j] + 1 + k]; }
    return f / a;
  };
  const legend = (id) => (document.getElementById(id).innerHTML = MODELS.map((m) => `<span><i class="${m === XG ? "hit" : ""}"${color(m) ? ` style="background:${color(m)}"` : ""}></i>${m}</span>`).join(""));
  legend("lg-bias"); legend("lg-h");
  P.line(document.getElementById("v-bias"), {
    height: 230, left: 44, yMin: 0, yFmt: (v) => fmt.pct(v, 0), xFmt: (v) => short(D.originDates[v]), title: "Forecast total as share of actual, by forecast date",
    xTicks: () => [0, 3, 6, 9, 11],
    series: () => MODELS.map((m) => ({ name: m, hit: m === XG, color: color(m), data: D.originDates.map((_, j) => ({ x: j, y: ratio(m, j) })) })),
  });
  const xr = D.originDates.map((_, j) => ratio(XG, j));
  document.getElementById("r-bias").innerHTML = `At every one of the 12 dates, XGBoost's total sits between <b>${fmt.pct(Math.min(...xr), 0)}</b> and <b>${fmt.pct(Math.max(...xr), 0)}</b> of what sold. Trained to minimise absolute error, it forecasts a typical day and skips the wholesale spikes that make up much of the volume.`;

  /* ---------- by horizon ---------- */
  P.line(document.getElementById("v-h"), {
    height: 230, left: 44, xMin: 1, xMax: D.H, yMin: 0, yFmt: (v) => v.toFixed(1), xFmt: (v) => `${v}d`, title: "WAPE by days ahead",
    xTicks: () => [1, 4, 7, 10, 14],
    series: () => MODELS.map((m) => ({ name: m, hit: m === XG, color: color(m), data: S[m].byH.map((v, i) => ({ x: i + 1, y: v })), fmt: (v) => v.toFixed(2) })),
  });
  const flat = (m) => Math.max(...S[m].byH) - Math.min(...S[m].byH);
  document.getElementById("r-h").innerHTML = `Error barely grows with distance: XGBoost moves ${flat(XG).toFixed(2)} WAPE from day 1 to day 14. Day-to-day noise, not the horizon, is what makes this demand hard.`;

  /* ---------- SKU table ---------- */
  P.table(document.getElementById("v-skus"), {
    maxH: 460, rows: () => D.sku.map((s) => ({ ...s, ...Object.fromEntries(MODELS.map((m) => ["w_" + m, s.wape[m]])), best: MODELS.reduce((a, m) => (s.wape[m] < s.wape[a] ? m : a)) })),
    sort: { key: "total", dir: -1 },
    selected: (r) => r.code === store.get().sku,
    onRow: (r) => store.set({ sku: r.code }),
    columns: [
      { key: "name", label: "SKU" },
      { key: "total", label: "Units, 2 years", num: true, fmt: (v) => fmt.int(v), narrow: false },
      { key: "zeroShare", label: "Days with no sale", num: true, fmt: (v) => fmt.pct(v, 0), narrow: false },
      ...MODELS.map((m) => ({ key: "w_" + m, label: m, num: true, fmt: (v, r) => (r.best === m ? `<b class="best${m === XG ? " hit" : ""}">${v.toFixed(2)}</b>` : v.toFixed(2)), html: true })),
    ],
  });

  /* ---------- methods ---------- */
  document.getElementById("m-data-p").textContent = `UCI Online Retail II: every line of every invoice from a UK online wholesaler of gifts and homeware, ${D.from} to ${D.to}. The repo's cleaning rules apply (no cancellations, returns, zero prices or duplicate lines), plus one addition: an order line that a cancellation exactly reverses (same customer, SKU and quantity) is removed too, which takes out ${fmt.int(D.cancelledUnits)} units that never shipped, including single orders of 80,995 and 74,215 units cancelled the same day. ${fmt.int(D.rows)} lines remain.`;
  document.getElementById("m-design-p").textContent = `The ${D.nSkus} SKUs with the most units sold become daily series on the shop's own trading calendar (${D.tradingDays} days; it never trades on Saturdays). ${D.originDates.length} forecast dates run every 14 trading days from ${D.originDates[0]} to ${D.originDates.at(-1)}. At each, every model sees only data up to that date and forecasts the next ${D.H} trading days for all ${D.nSkus} SKUs.`;

  /* ---------- render ---------- */
  function render(st) {
    setSku(st.sku); setModel(st.model);
    const s = byCode[st.sku];
    status.innerHTML = `<span class="num">${fmt.int(s.total)}</span> units over two years · max <span class="num">${fmt.int(s.maxDay)}</span> in a day`;
    const clipped = s.history.filter((v) => v > cap(s)).length;
    document.getElementById("fc-q").textContent = `${s.name}: units sold each trading day, with the ${st.model} forecast made at each of the 12 forecast dates for the 14 days after it.${clipped ? ` ${clipped} wholesale spike${clipped > 1 ? "s" : ""} (up to ${fmt.int(s.maxDay)} units) run off the top of the scale.` : ""}`;
    document.getElementById("lg-fc-m").innerHTML = `<i class="${st.model === XG ? "hit" : ""}"${st.model !== XG ? ' style="background:#f4f4f5"' : ""}></i>${st.model} forecast`;
    const bestM = MODELS.reduce((a, m) => (s.wape[m] < s.wape[a] ? m : a));
    document.getElementById("r-fc").innerHTML = s.zeroShare > 0.3
      ? `This SKU sells on only ${fmt.pct(1 - s.zeroShare, 0)} of trading days, in bursts. Every model misses by about as much as it sells (WAPE ${s.wape[st.model].toFixed(2)} for ${st.model}).`
      : `${st.model} scores WAPE <b>${s.wape[st.model].toFixed(2)}</b> on this SKU; the best model here is ${bestM} (${s.wape[bestM].toFixed(2)}).`;
    document.getElementById("score-q").textContent = `WAPE on ${s.name.toLowerCase()}, lower is better. Hover a bar for the all-SKU score.`;
    document.getElementById("score-kv").replaceChildren(...[["All 20 SKUs", "WAPE · units off per day · total"], ...D.summary.map((r) => [r.model, `${r.wape.toFixed(2)} · ${r.mae.toFixed(1)} · ${fmt.pct(1 + r.bias, 0)}`])].flatMap(([k, v], i) => [h("dt", {}, k), h("dd", { class: k === "XGBoost" ? "hit" : "" }, v)]));
  document.getElementById("r-score").innerHTML = `Across all 20 SKUs XGBoost is best on <b>${D.sku.filter((x) => MODELS.every((m) => x.wape[XG] <= x.wape[m])).length}</b>. Prophet, with the repo's settings, loses to a 28-day average overall (${S.Prophet.wape.toFixed(2)} vs ${S[MA].wape.toFixed(2)}).`;
    window.dispatchEvent(new Event("panel:redraw"));
  }
  store.sub(render);
  render(store.get());
})();
