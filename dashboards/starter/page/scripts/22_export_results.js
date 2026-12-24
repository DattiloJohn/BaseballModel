/* Saves a query's result as a CSV or Excel file. */
// ---------------------------------------------------------------- export the query result (CSV, Excel)
// Every row the page kept, at full precision, with dates as the result table prints them (zoned ones in Eastern time).
let lastResult = null;   // { columns, rows, capped } of the last run that returned columns

function offerExport(result) {
  lastResult = result;
  $("export-csv").hidden = $("export-excel").hidden = $("pin-result").hidden = !result;
  $("export-note").textContent = "";
  showComparison();
}

/** A date or timestamp (milliseconds) as text: "2026-05-01" or "2026-05-01 19:05:00". */
function exportDate(ms, type) {
  if (!(Math.abs(ms) <= 8.64e15)) return String(ms);
  const [day, time] = new Date(ms).toISOString().slice(0, -1).split("T");
  return type === "DATE" ? day : `${day} ${time.replace(/\.000$/, "")}`;
}

function csvField(text) {
  return text === "" || /[",\r\n]|^\s|\s$/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}
/** UTF-8 with a byte-order mark (so Excel reads accented names), a missing value as an empty field. */
function csvFile({ columns, rows }) {
  const parts = [`﻿${columns.map(c => csvField(csvValue(c.name))).join(",")}\r\n`];
  const cell = (c, v) => v === null || v === undefined ? "" : c.role === "date" && typeof v === "number" ? exportDate(v, c.type) : csvField(csvValue(v));
  for (let start = 0; start < rows; start += 10000) {
    let part = "";
    for (let i = start; i < Math.min(rows, start + 10000); i++) part += `${columns.map(c => cell(c, c.values[i])).join(",")}\r\n`;
    parts.push(part);
  }
  return new Blob(parts, { type: "text/csv;charset=utf-8" });
}

// An .xlsx file is a zip of XML parts. The sheet is written and compressed a block of rows at a time,
// so a result of hundreds of thousands of rows never has to exist as one string.
const EXCEL_MAX_COLUMNS = 16384, EXCEL_MAX_TEXT = 32767;
const XML_UNWRITABLE = /[\x00-\x08\x0B\x0C\x0E-\x1F￾￿]|[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;
function xmlText(text) {
  return text.slice(0, EXCEL_MAX_TEXT).replace(XML_UNWRITABLE, "")
    .replace(/_(?=x[0-9A-Fa-f]{4}_)/g, "_x005F_")   // Excel would read "_x0041_" as a character code
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/\r/g, "&#13;");
}
function columnLetters(index) {   // 0 -> A, 26 -> AA
  let letters = "";
  for (let n = index + 1; n; n = Math.floor((n - 1) / 26)) letters = String.fromCharCode(65 + (n - 1) % 26) + letters;
  return letters;
}
const textCell = (ref, text, style = "") => `<c r="${ref}"${style} t="inlineStr"><is><t xml:space="preserve">${xmlText(text)}</t></is></c>`;
/** One cell, typed by its column: a number, a date, true/false or text; nothing for a missing value. */
function excelCell(ref, c, v) {
  if (v === null || v === undefined) return "";
  if (c.role === "date" && typeof v === "number") {
    const day = v / 86400000 + 25569;   // Excel counts days from 1899-12-30, and has no dates before 1900
    if (day >= 61 && day < 2958466) return `<c r="${ref}" s="${c.type === "DATE" ? 2 : 3}"><v>${day}</v></c>`;
    return textCell(ref, exportDate(v, c.type));
  }
  if (c.role === "numeric" && typeof v === "number") return `<c r="${ref}"><v>${v}</v></c>`;
  if (c.type === "BOOLEAN") return `<c r="${ref}" t="b"><v>${v === "true" ? 1 : 0}</v></c>`;
  return textCell(ref, String(v));
}
const XML_HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
const SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
function* sheetParts({ columns, rows }) {
  const letters = columns.map((_, j) => columnLetters(j));
  const width = c => {
    if (c.role === "date") return Math.max(c.name.length + 2, c.type === "DATE" ? 12 : 20);
    let longest = c.name.length;
    for (let i = 0; i < Math.min(rows, 200); i++) longest = Math.max(longest, String(c.values[i] ?? "").length);
    return Math.min(60, Math.max(8, longest + 2));
  };
  yield `${XML_HEAD}<worksheet xmlns="${SHEET_NS}"><sheetViews><sheetView workbookViewId="0">` +
    '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft" activeCell="A2" sqref="A2"/></sheetView></sheetViews>' +
    `<cols>${columns.map((c, j) => `<col min="${j + 1}" max="${j + 1}" width="${width(c)}" customWidth="1"/>`).join("")}</cols>` +
    `<sheetData><row r="1">${columns.map((c, j) => textCell(`${letters[j]}1`, c.name, ' s="1"')).join("")}</row>`;
  for (let start = 0; start < rows; start += 2000) {
    let part = "";
    for (let i = start; i < Math.min(rows, start + 2000); i++) {
      const r = i + 2;
      part += `<row r="${r}">${columns.map((c, j) => excelCell(`${letters[j]}${r}`, c, c.values[i])).join("")}</row>`;
    }
    yield part;
  }
  yield "</sheetData></worksheet>";
}
function workbookFiles(result) {
  const type = "application/vnd.openxmlformats-officedocument.spreadsheetml";
  const relations = list => `${XML_HEAD}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">` +
    `${list.map(([kind, target], i) => `<Relationship Id="rId${i + 1}" Type="${REL_NS}/${kind}" Target="${target}"/>`).join("")}</Relationships>`;
  const xf = (format, font, more = "") => `<xf numFmtId="${format}" fontId="${font}" fillId="0" borderId="0" xfId="0"${more}/>`;
  return [
    ["[Content_Types].xml", [`${XML_HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">` +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>' +
      `<Override PartName="/xl/workbook.xml" ContentType="${type}.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="${type}.worksheet+xml"/>` +
      `<Override PartName="/xl/styles.xml" ContentType="${type}.styles+xml"/></Types>`]],
    ["_rels/.rels", [relations([["officeDocument", "xl/workbook.xml"]])]],
    ["xl/workbook.xml", [`${XML_HEAD}<workbook xmlns="${SHEET_NS}" xmlns:r="${REL_NS}"><sheets><sheet name="Query" sheetId="1" r:id="rId1"/></sheets></workbook>`]],
    ["xl/_rels/workbook.xml.rels", [relations([["worksheet", "worksheets/sheet1.xml"], ["styles", "styles.xml"]])]],
    // cell styles: 0 plain, 1 the bold header, 2 a date, 3 a date and time
    ["xl/styles.xml", [`${XML_HEAD}<styleSheet xmlns="${SHEET_NS}"><numFmts count="2"><numFmt numFmtId="164" formatCode="yyyy-mm-dd"/><numFmt numFmtId="165" formatCode="yyyy-mm-dd hh:mm:ss"/></numFmts>` +
      '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>' +
      '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>' +
      '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>' +
      '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>' +
      `<cellXfs count="4">${xf(0, 0)}${xf(0, 1, ' applyFont="1"')}${xf(164, 0, ' applyNumberFormat="1"')}${xf(165, 0, ' applyNumberFormat="1"')}</cellXfs>` +
      '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>']],
    ["xl/worksheets/sheet1.xml", sheetParts(result)],
  ];
}

const CRC_TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1;
  return n >>> 0;
});
/** Compresses one zip entry from its text parts, counting its size and checksum on the way. */
async function deflate(parts) {
  const encoder = new TextEncoder(), source = parts[Symbol.iterator]();
  let crc = 0xFFFFFFFF, size = 0;
  const raw = new ReadableStream({
    pull(controller) {
      const { value, done } = source.next();
      if (done) { controller.close(); return; }
      const bytes = encoder.encode(value);
      for (let i = 0; i < bytes.length; i++) crc = CRC_TABLE[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
      size += bytes.length;
      controller.enqueue(bytes);
    },
  });
  const data = await new Response(raw.pipeThrough(new CompressionStream("deflate-raw"))).blob();
  return { data, size, crc: (crc ^ 0xFFFFFFFF) >>> 0 };
}
/** A little-endian zip record from [bytes, value] fields. */
function zipRecord(fields) {
  const view = new DataView(new ArrayBuffer(fields.reduce((n, [bytes]) => n + bytes, 0)));
  let at = 0;
  for (const [bytes, value] of fields) {
    if (bytes === 2) view.setUint16(at, value, true); else view.setUint32(at, value, true);
    at += bytes;
  }
  return view.buffer;
}
async function zipFile(files, mime) {
  const body = [], directory = [];
  const now = new Date();
  const time = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
  const date = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
  let offset = 0, directorySize = 0;
  for (const [name, parts] of files) {
    const { data, size, crc } = await deflate(parts);
    if (size >= 0xFFFFFFFF || offset + data.size >= 0xFFFFFFFF) throw new Error("the result is too large for an Excel file. Export CSV instead.");
    const label = new TextEncoder().encode(name);
    // version, UTF-8 names, deflate, time, date, checksum, compressed and full size, name length, extra length
    const shared = [[2, 20], [2, 0x0800], [2, 8], [2, time], [2, date], [4, crc], [4, data.size], [4, size], [2, label.length], [2, 0]];
    body.push(zipRecord([[4, 0x04034B50], ...shared]), label, data);
    directory.push(zipRecord([[4, 0x02014B50], [2, 20], ...shared, [2, 0], [2, 0], [2, 0], [4, 0], [4, offset]]), label);
    offset += 30 + label.length + data.size;
    directorySize += 46 + label.length;
  }
  const end = zipRecord([[4, 0x06054B50], [2, 0], [2, 0], [2, files.length], [2, files.length], [4, directorySize], [4, offset], [2, 0]]);
  return new Blob([...body, ...directory, end], { type: mime });
}
async function excelFile(result) {
  if (result.columns.length > EXCEL_MAX_COLUMNS) throw new Error(`Excel holds at most ${EXCEL_MAX_COLUMNS.toLocaleString()} columns. Export CSV instead.`);
  return zipFile(workbookFiles(result), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
}

function saveFile(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}
async function exportResult(button, extension, build) {
  const result = lastResult;
  if (!result) return;
  const note = $("export-note"), two = n => String(n).padStart(2, "0"), now = new Date();
  const name = `query_${now.getFullYear()}-${two(now.getMonth() + 1)}-${two(now.getDate())}_${two(now.getHours())}${two(now.getMinutes())}${two(now.getSeconds())}.${extension}`;
  button.disabled = true;
  note.textContent = `Preparing ${name}…`;
  await new Promise(resolve => setTimeout(resolve, 30));   // let the note show before the work starts
  try {
    saveFile(await build(result), name);
    note.textContent = `Downloaded ${name}: ${result.rows.toLocaleString()} row${result.rows === 1 ? "" : "s"}${result.capped ? " (the first ones only)" : ""}.`;
  } catch (e) {
    note.textContent = `The export did not work: ${e.message}`;
  } finally {
    button.disabled = false;
  }
}

