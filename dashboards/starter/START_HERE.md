# My Dashboard

This folder is one web page and everything it needs. The page has three parts:

- **Explorer**: pick a table, pick a chart, filter, compare, download.
- **Data**: ask questions in SQL, see every table and column, export results.
- **My section**: an example tab for you to change.

## The three commands

Open the Terminal app and paste them one at a time. Start with this one, which goes to the project's folder:

```bash
cd PROJECT_FOLDER
```

**Full build**: copies the newest numbers out of the database and makes the page. Run it after the data changes.

```bash
PYTHON -m dashboards.FOLDER_NAME.build_dashboard
```

**Quick rebuild**: keeps the numbers and remakes only the page. Run it after you change a file here.
(Four settings need the full build instead; the top of `settings.toml` names them.)

```bash
PYTHON -m dashboards.FOLDER_NAME.build_dashboard --reuse
```

**Open the page**: leave this running, and open the address it prints in your browser.

```bash
PYTHON -m dashboards.FOLDER_NAME.serve
```

## What do you want to change?

You can do most things in the first three files. None of them needs programming, except the last.

| I want to change… | Open this file |
| --- | --- |
| The title, theme, text size, first chart, team colors, which tables are shown | `settings.toml` |
| Which players and teams the Compare tab offers, and their statistics | `settings.toml`, under `[compare_players]` and `[compare_teams]` |
| What a column means (the text shown under the mouse) | `column_descriptions.csv` (opens in Excel) |
| My own tab: its question, its layout, its chart | `page/scripts/34_my_section.js` |
| The Explorer, the Data tab, the charts or the colors of a theme | These are shared by all your dashboards: see “The shared page” below |

After a change, run the quick rebuild and reload the page in your browser. To change which tables are shown, run the
full build.

## How the page is made

```
database  →  one file per table  →  the page  →  your browser
             export_tables.py       page_builder.py   serve.py
```

1. `build_dashboard.py` runs the steps in order. Read this one first.
2. `settings.py` reads `settings.toml` and tells you if something is mistyped.
3. `export_tables.py` copies each table into a small file. The database is never changed.
4. `descriptions.py` adds new columns to `column_descriptions.csv`.
5. `page_builder.py` joins the shared page and the files in `page/` into one finished page.
6. `serve.py` shows the page on this computer; `saved_choices.py` keeps the queries and charts you save.

`page/` holds only what is this dashboard's own. Everything else is the shared page.

## The shared page

All your dashboards are one page with different data. It is kept once, in the folder
`sports-core/src/sports_core/dashboard_page/page/`, so a change there reaches **every** dashboard:

- `html/` holds the words, boxes and buttons.
- `styles/` holds the colors, sizes and spacing.
- `scripts/` holds what the page does. The numbers give the order in which the files are read, and the first
  lines of each file say in plain words what it is for. The menu of charts is `05_chart_menu.js`; the colors of the
  themes are in `00_theme_and_fonts.js`.

After a change there, follow “The page every dashboard shares” in the `README.md` of `sports-core`.

Do not edit the files the build makes (`FOLDER_NAME_dashboard.html`, `FOLDER_NAME_data.json` and
`FOLDER_NAME_parquet/`): the next build replaces them.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| “Please correct settings.toml” | The message names the line or the setting. Usually a quotation mark is missing. |
| “The database … cannot be opened” | Another program is writing to it. Wait until it has finished. |
| “Port … is in use” | The page is probably open already. Otherwise change `port` in `settings.toml`. |
| The page looks unchanged | Run the quick rebuild, then reload the page. |
| A new theme, text size or first chart does not appear | The page remembers what you last chose in this browser. For the theme and text size, press “Reset to defaults” under Settings. To see everything as a first-time visitor does, open the address in a private window. |
| The page stays on “Loading” after you changed a file in `page/scripts/` | There is a typing mistake in that file, such as a missing quotation mark or bracket. Undo the last change and run the quick rebuild. |
| The page stays on “Loading” | Open it with the address that `serve` prints, not by double-clicking the file. The page also needs the internet, to load its chart and database tools. |

## Who can see it

Only this computer. The page and the files beside it hold a copy of your data, so sending them to someone sends
the data too.
