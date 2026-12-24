/* YOUR FILE. An example of a tab of your own, in three steps: the question, the layout, the chart.
   Nothing else on the page depends on this file. The rest of the page is shared by all the dashboards.

   TO ADD ANOTHER TAB: copy the lines from "COPY FROM HERE" to "COPY TO HERE" and paste them at the end of
   this file. In the copy, change "My section" to your tab's name, then change the three steps. */
// ---------------------------------------------------------------- my section
if (SETTINGS.show_my_section)   // settings.toml can hide this example; a copy is always shown
// ↓↓↓ COPY FROM HERE
addTab("My section", async panel => {
  // 1. THE QUESTION: which numbers do you want? This is SQL, as on the Data tab.
  //    (Here: the table and column named under [first_chart] in settings.toml, or the first ones there are.)
  const table = FIRST_CHART?.table || EXAMPLE_TABLE;
  const column = FIRST_CHART?.across || TABLES.get(table).columns[0].name;
  const rows = await askOnce(`
    SELECT CAST(${q(column)} AS VARCHAR) AS name, count(*) AS how_many
    FROM ${tableRef(table)}
    GROUP BY 1
    ORDER BY how_many DESC
    LIMIT 15`);

  // 2. THE LAYOUT: what goes on the tab. chartHolder() leaves room for a chart, dataTable() writes a table.
  panel.innerHTML = `
    <div class="stage">
      <div class="card">
        <h2>The 15 most common values of ${esc(column)}</h2>
        <p>An example to copy. Change it in page/scripts/34_my_section.js, or hide it in settings.toml.</p>
        ${chartHolder(`Rows for each ${column}`)}
      </div>
      <div class="card">
        ${dataTable([[esc(column)], ["Rows", true]], rows.map(row => [esc(row.name ?? "(empty)"), fmt(row.how_many)]))}
      </div>
    </div>`;

  // 3. THE CHART: "bar", "line", "pie" and more. `labels` go along the bottom, `data` is the height of each bar.
  mountChart(panel, {
    type: "bar",
    data: {
      labels: rows.map(row => row.name ?? "(empty)"),
      datasets: [{ label: "Rows", data: rows.map(row => row.how_many), backgroundColor: token("--single") }],
    },
    options: chartOptions(axis(column), axis("Rows")),
  });
});
// ↑↑↑ COPY TO HERE
