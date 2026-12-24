/* The menu of charts. Each entry names one chart and lists the boxes the viewer fills in for it
   (which column goes across, which goes up, and so on). To hide a chart, remove its entry here.
   Keep Histogram, Scatter, Trend, Bars and Rows: the page opens with them and suggests them. */
// ---------------------------------------------------------------- chart definitions
// Each field: id, label, kind ("column" | "columns" | "number" | "select" | "check"), roles it accepts.
const USES_MEASURE = new Set(["line", "bar", "pivot"]);   // charts with a Measure and an optional "Of column"
const ID_PATTERN = /(^|_)(id|pk|key)(_|$)|ID$|Id$|gamePk|_uuid$|^key_/;
const TIME_PATTERN = /season|year|month|^day|date|_ts$/i;   // poor defaults for a measured value
const BUCKET_OPTIONS = [["auto", "Each value (numbers) / day"], ["week", "Week"], ["month", "Month"], ["year", "Year"], ["bins", "40 equal bins"]];
const CHARTS = {
  histogram: {
    label: "Histogram",
    fields: [
      { id: "x", label: "Column", kind: "column", roles: ["numeric", "date"] },
      { id: "group", label: "Split by (up to 3 columns)", kind: "group", roles: ["category", "numeric", "date"], max: 3 },
      { id: "bins", label: "Bins", kind: "number", min: 5, max: 200, default: 40 },
      { id: "trim", label: "Clip to the 1st–99th percentile", kind: "check", default: false },
    ],
  },
  scatter: {
    label: "Scatter",
    fields: [
      { id: "x", label: "X", kind: "column", roles: ["numeric", "date"] },
      { id: "y", label: "Y", kind: "column", roles: ["numeric"] },
      { id: "group", label: "Color by (up to 3 columns)", kind: "group", roles: ["category", "numeric", "date"], max: 3 },
      { id: "points", label: "Points drawn (sample; the tooltips’ sample when every point is drawn)", kind: "number", min: 200, max: 20000, default: 4000 },
      { id: "fit", label: "Fitted line and r", kind: "check", default: true },
    ],
  },
  line: {
    label: "Trend",
    fields: [
      { id: "x", label: "X (time or number)", kind: "column", roles: ["date", "numeric"] },
      { id: "bucket", label: "Step", kind: "select", options: BUCKET_OPTIONS, default: "auto" },
      { id: "agg", label: "Measure", kind: "select", options: Object.entries(AGGREGATIONS).map(([k, a]) => [k, a.label]), default: "mean" },
      { id: "y", label: "Of column", kind: "column", roles: ["numeric"], optional: true },
      { id: "group", label: "Split by (up to 3 columns)", kind: "group", roles: ["category", "numeric", "date"], max: 3 },
      { id: "ci", label: "95% interval (mean, median, percentiles, SD)", kind: "check", default: true },
    ],
  },
  bar: {
    label: "Bars",
    fields: [
      { id: "x", label: "Category", kind: "column", roles: ["category", "numeric", "date"] },
      { id: "agg", label: "Measure", kind: "select", options: Object.entries(AGGREGATIONS).map(([k, a]) => [k, a.label]), default: "count" },
      { id: "y", label: "Of column", kind: "column", roles: ["numeric"], optional: true },
      { id: "group", label: "Split by (up to 3 columns)", kind: "group", roles: ["category", "numeric", "date"], max: 3 },
      { id: "sort", label: "Order", kind: "select", options: [["label", "By category"], ["value", "By value, largest first"]], default: "label" },
      { id: "ci", label: "95% interval (mean, median, percentiles, SD)", kind: "check", default: true },
    ],
  },
  box: {
    label: "Box plot",
    fields: [
      { id: "y", label: "Values", kind: "column", roles: ["numeric"] },
      { id: "x", label: "By category", kind: "column", roles: ["category", "numeric"], optional: true },
      { id: "ci", label: "95% interval of the mean", kind: "check", default: true },
    ],
  },
  heat: {
    label: "Heatmap",
    fields: [
      { id: "x", label: "X", kind: "column", roles: ["numeric"] },
      { id: "y", label: "Y", kind: "column", roles: ["numeric"] },
      { id: "z", label: "Shade by the mean of (blank: row count)", kind: "column", roles: ["numeric"], optional: true },
      { id: "bins", label: "Cells per axis", kind: "number", min: 5, max: 100, default: 30 },
    ],
  },
  violin: {
    label: "Violin",
    fields: [
      { id: "y", label: "Values", kind: "column", roles: ["numeric"] },
      { id: "x", label: "By category", kind: "column", roles: ["category", "numeric"], optional: true },
      { id: "shape", label: "Shape", kind: "select", options: [["violin", "Violins"], ["ridgeline", "Ridgeline"]], default: "violin" },
    ],
  },
  regression: {
    label: "Regression",
    fields: [
      { id: "y", label: "Outcome", kind: "column", roles: ["numeric"] },
      { id: "cols", label: "Predictors (1–8 numeric columns)", kind: "columns", roles: ["numeric"], max: 8 },
    ],
  },
  pivot: {
    label: "Pivot",
    fields: [
      { id: "r1", label: "Rows", kind: "column", roles: ["category", "numeric", "date"], prefer: "category" },
      { id: "r2", label: "Then rows (subtotals)", kind: "column", roles: ["category", "numeric", "date"], optional: true },
      { id: "c1", label: "Columns", kind: "column", roles: ["category", "numeric", "date"], optional: true },
      { id: "agg", label: "Measure", kind: "select", options: Object.entries(AGGREGATIONS).map(([k, a]) => [k, a.label]), default: "count" },
      { id: "y", label: "Of column", kind: "column", roles: ["numeric"], optional: true },
      { id: "shade", label: "Shade the cells by value", kind: "check", default: false },
    ],
  },
  corr: {
    label: "Correlation",
    fields: [{ id: "cols", label: "Numeric columns (2–16)", kind: "columns", roles: ["numeric"], max: 16 }],
  },
  table: {
    label: "Rows",
    fields: [
      { id: "cols", label: "Columns", kind: "columns", roles: ["numeric", "category", "date"], max: Infinity, all: true },
      { id: "rows", label: "Rows", kind: "select", options: [["all", "All rows"], ["1000", "First 1,000"], ["100", "First 100"]], default: "all" },
      { id: "order", label: "Order", kind: "select", options: [["newest", "Newest first"], ["oldest", "Oldest first"], ["table", "Table order"]], default: "newest" },
    ],
  },
};

// ---------------------------------------------------------------- more chart types
// The kinds of chart that Tableau, Power BI and Domo list and this page lacked. They draw from the same loaded columns, show their SQL
// and offer their numbers like the older charts. `fixed` holds what a variant of a shared drawing function sets (its layout or shape).
const SUM_OR_COUNT = [["count", "Count of rows"], ["sum", "Sum"]];
const ALL_AGGS = Object.entries(AGGREGATIONS).map(([k, a]) => [k, a.label]);
const ROLES_ANY = ["category", "numeric", "date"];
const FIELD = {
  cat: { id: "x", label: "Category", kind: "column", roles: ROLES_ANY, prefer: "category" },
  time: { id: "x", label: "X (time or number)", kind: "column", roles: ["date", "numeric"] },
  y: { id: "y", label: "Of column", kind: "column", roles: ["numeric"], optional: true },
  agg: (options, dflt, label = "Measure") => ({ id: "agg", label, kind: "select", options, default: dflt }),
  split: label => ({ id: "group", label, kind: "group", roles: ROLES_ANY, max: 3 }),
  sort: { id: "sort", label: "Order", kind: "select", options: [["label", "By category"], ["value", "By value, largest first"]], default: "label" },
  bucket: { id: "bucket", label: "Step", kind: "select", options: BUCKET_OPTIONS, default: "auto" },
  top: (dflt, max, min = 2) => ({ id: "top", label: `Parts shown (${min} to ${max}; the rest become “Other”)`, kind: "number", min, max, default: dflt }),
};
const STACK_FIELDS = [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.split("Stack by (up to 3 columns)"), FIELD.sort];
const AREA_FIELDS = [FIELD.time, FIELD.bucket, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.split("Layers (up to 3 columns)")];
const MORE_CHARTS = {
  stacked: { label: "Stacked bars", group: "Compare", fixed: { layout: "stack" }, fields: STACK_FIELDS },
  stacked100: { label: "100% stacked bars", group: "Compare", fixed: { layout: "percent" }, fields: STACK_FIELDS },
  lollipop: { label: "Lollipop", group: "Compare", fields: [FIELD.cat, FIELD.agg(ALL_AGGS, "count"), FIELD.y, FIELD.sort] },
  radar: { label: "Radar", group: "Compare", fields: [FIELD.cat, FIELD.agg(ALL_AGGS, "mean"), FIELD.y, FIELD.split("One outline for each (up to 3 columns)"), FIELD.top(8, 12, 3)] },
  waterfall: { label: "Waterfall", group: "Compare", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "sum"), FIELD.y, FIELD.sort] },
  pareto: { label: "Pareto", group: "Compare", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(12, 40)] },
  combo: { label: "Bars and line", group: "Compare", fields: [FIELD.cat, FIELD.agg(ALL_AGGS, "mean", "Bars: measure"), { ...FIELD.y, label: "Bars: of column" },
    { id: "agg2", label: "Line: measure", kind: "select", options: ALL_AGGS, default: "count" },
    { id: "y2", label: "Line: of column (blank: the bars' column)", kind: "column", roles: ["numeric"], optional: true },
    { id: "ownAxis", label: "Give the line its own axis (right)", kind: "check", default: false }, FIELD.sort] },
  pie: { label: "Pie", group: "Parts of a whole", fixed: { shape: "pie" }, fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(6, 8)] },
  donut: { label: "Donut", group: "Parts of a whole", fixed: { shape: "doughnut" }, fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(6, 8)] },
  polar: { label: "Polar area", group: "Parts of a whole", fixed: { shape: "polarArea" }, fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(6, 8)] },
  funnel: { label: "Funnel", group: "Parts of a whole", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(8, 12)] },
  area: { label: "Area", group: "Over time", fixed: { layout: "area" }, fields: [FIELD.time, FIELD.bucket, FIELD.agg(ALL_AGGS, "count"), FIELD.y, FIELD.split("One area for each (up to 3 columns)")] },
  stackedArea: { label: "Stacked area", group: "Over time", fixed: { layout: "stack" }, fields: AREA_FIELDS },
  area100: { label: "100% stacked area", group: "Over time", fixed: { layout: "percent" }, fields: AREA_FIELDS },
  stream: { label: "Stream", group: "Over time", fixed: { layout: "stream" }, fields: AREA_FIELDS },
  step: { label: "Step line", group: "Over time", fixed: { layout: "step" }, fields: [FIELD.time, FIELD.bucket, FIELD.agg(ALL_AGGS, "count"), FIELD.y, FIELD.split("One line for each (up to 3 columns)")] },
  slope: { label: "Slope", group: "Over time", fields: [{ ...FIELD.cat, label: "Period (the first and last values are compared)" }, FIELD.agg(ALL_AGGS, "mean"), FIELD.y, FIELD.split("One line for each (up to 3 columns)")] },
  bump: { label: "Bump (ranks)", group: "Over time", fields: [{ ...FIELD.cat, label: "Period" }, FIELD.agg(ALL_AGGS, "mean"), FIELD.y, FIELD.split("Ranked items (up to 3 columns)")] },
  bubble: { label: "Bubble", group: "Relationships", fields: [{ id: "x", label: "One bubble for each", kind: "column", roles: ROLES_ANY, prefer: "category" },
    { id: "mx", label: "X axis column", kind: "column", roles: ["numeric"] }, { id: "my", label: "Y axis column", kind: "column", roles: ["numeric"] },
    { id: "ms", label: "Size column (blank: row count)", kind: "column", roles: ["numeric"], optional: true },
    FIELD.agg(ALL_AGGS.filter(([k]) => k !== "count"), "mean", "Measure of X and Y")] },
  gauge: { label: "Gauge", group: "Single values", fields: [FIELD.agg(ALL_AGGS, "mean"), FIELD.y,
    { id: "max", label: "Scale maximum (0: automatic)", kind: "number", min: 0, max: 1e12, default: 0 }] },
  kpi: { label: "KPI cards", group: "Single values", fields: [FIELD.agg(ALL_AGGS, "mean"), FIELD.y, FIELD.split("A card for each value of (up to 3 columns)")] },
};
Object.assign(CHARTS, MORE_CHARTS);
for (const key of ["stacked", "stacked100", "lollipop", "radar", "waterfall", "pareto", "combo", "pie", "donut", "polar", "funnel", "area", "stackedArea", "area100",
  "stream", "step", "slope", "bump", "gauge", "kpi"]) USES_MEASURE.add(key);

// ---- the second round: charts drawn on the canvas itself (shapes the chart library has no type for) and a few more on its types
const SHAPE_CHARTS = {
  treemap: { label: "Treemap", group: "Parts of a whole", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.split("Then split each by (one column)"), FIELD.top(20, 40)] },
  sunburst: { label: "Sunburst", group: "Parts of a whole", fields: [{ ...FIELD.cat, label: "Inner ring" }, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.split("Outer rings (up to 3 columns)"), FIELD.top(8, 12)] },
  packed: { label: "Packed bubbles", group: "Parts of a whole", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(30, 60, 3)] },
  waffle: { label: "Waffle", group: "Parts of a whole", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(6, 8)] },
  marimekko: { label: "Marimekko", group: "Parts of a whole", fields: [{ ...FIELD.cat, label: "Column (its width is its total)" }, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, { ...FIELD.split("Segments (one column)"), max: 1 }, FIELD.top(12, 20)] },
  wordcloud: { label: "Word cloud", group: "Parts of a whole", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, FIELD.top(60, 120, 5)] },
  sankey: { label: "Sankey", group: "Flow", fields: [{ ...FIELD.cat, label: "From (left column)" }, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, { ...FIELD.split("Then to (up to 3 more columns)") }, FIELD.top(8, 12)] },
  pyramid: { label: "Population pyramid", group: "Compare", fields: [FIELD.cat, FIELD.agg(SUM_OR_COUNT, "count"), FIELD.y, { ...FIELD.split("Sides (the first two values of one column)"), max: 1 }, FIELD.sort] },
  dumbbell: { label: "Dumbbell", group: "Compare", fields: [FIELD.cat, FIELD.agg(ALL_AGGS, "mean"), FIELD.y, { ...FIELD.split("Dots (a column with two or more values)"), max: 1 }, FIELD.sort] },
  bullet: { label: "Bullet", group: "Compare", fields: [FIELD.cat, FIELD.agg(ALL_AGGS, "mean", "Bar: measure"), { ...FIELD.y, label: "Bar: of column" },
    { id: "agg2", label: "Target mark: measure", kind: "select", options: ALL_AGGS, default: "median" }, { id: "y2", label: "Target mark: of column (blank: the bar's column)", kind: "column", roles: ["numeric"], optional: true }, FIELD.sort] },
  strip: { label: "Strip plot", group: "Distribution", fields: [{ ...FIELD.cat, label: "Category" }, { id: "y", label: "Values", kind: "column", roles: ["numeric"] }] },
  spc: { label: "Control chart", group: "Over time", fields: [FIELD.time, FIELD.bucket, FIELD.agg(ALL_AGGS, "mean"), FIELD.y] },
  highlow: { label: "High-low", group: "Over time", fixed: { candle: false }, fields: [FIELD.time, FIELD.bucket, { id: "y", label: "Values", kind: "column", roles: ["numeric"] }] },
  candlestick: { label: "Candlestick", group: "Over time", fixed: { candle: true }, fields: [FIELD.time, FIELD.bucket, { id: "y", label: "Values (open and close are the first and last in each step)", kind: "column", roles: ["numeric"] }] },
  gantt: { label: "Gantt", group: "Over time", fields: [{ ...FIELD.cat, label: "One bar for each" }, { id: "start", label: "Start", kind: "column", roles: ["date"] }, { id: "end", label: "End", kind: "column", roles: ["date"] }, FIELD.top(25, 40)] },
  calendar: { label: "Calendar", group: "Over time", fields: [{ id: "x", label: "Date", kind: "column", roles: ["date"] }, FIELD.agg(ALL_AGGS, "count"), FIELD.y] },
};
Object.assign(MORE_CHARTS, SHAPE_CHARTS);
Object.assign(CHARTS, SHAPE_CHARTS);
for (const key of ["treemap", "sunburst", "packed", "waffle", "marimekko", "wordcloud", "sankey", "pyramid", "dumbbell", "bullet", "calendar"]) USES_MEASURE.add(key);

