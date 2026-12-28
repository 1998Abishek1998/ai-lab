// Checks the UI's pure logic (ui/logic.js) and the CSP rule. No browser needed.
// Run: node tests/test_ui.mjs   (prints ok)
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { MAX_VALUES, parseCsv, decimate, extent, inlineRuns, num, parseColumn, parseImages, parseTrips, parseValues, ticks, windowCap } from "../ui/logic.js";

const throws = (fn, part) => assert.throws(fn, (e) => e.message.includes(part), part);
const row = (x) => Array(64).fill(x).join(",");

// CSV: quoted fields, "" inside quotes, new lines inside quotes, CRLF, BOM, blank lines
assert.deepEqual(parseCsv('a,b\n1,2\n'), [["a", "b"], ["1", "2"]]);
assert.deepEqual(parseCsv('name,score\n"Smith, Jo",3\n"say ""hi""",4'), [["name", "score"], ["Smith, Jo", "3"], ['say "hi"', "4"]]);
assert.deepEqual(parseCsv('note,x\r\n"line one\nline two",5\r\n\r\n,6'), [["note", "x"], ["line one\nline two", "5"], ["", "6"]]);
assert.deepEqual(parseCsv('\uFEFFdistance_km,traffic'), [["distance_km", "traffic"]]);   // Excel's BOM is not part of the name
assert.deepEqual(parseCsv('" padded " , "x" ,y'), [[" padded ", "x", "y"]]);            // quoted spaces kept, outside ones dropped
assert.deepEqual(parseCsv('a\n\n  \nb'), [["a"], ["b"]]);
assert.deepEqual(parseCsv('a,"b"\n"",c'), [["a", "b"], ["", "c"]]);                      // "" alone is an empty cell
throws(() => parseCsv('a,"never closed\n1,2'), "closing quote is missing");

// text columns with commas no longer shift the numbers
assert.deepEqual(parseTrips('city,distance_km,traffic,hour\n"Kathmandu, Thamel",5,0,3'), [{ distance_km: 5, traffic: 0, hour: 3 }]);
assert.deepEqual(parseColumn('ts,"label, long",value\n1,"spike, big",180\n2,ok,100', 3), [180, 100]);

// a 1,000,000-row export: fast path, quick
const big = "value\n" + Array.from({ length: MAX_VALUES }, (_, i) => i % 100).join("\n");
let t0 = Date.now();
assert.equal(parseColumn(big, 1).length, MAX_VALUES);
assert.ok(Date.now() - t0 < 3000, `1M-row column took ${Date.now() - t0} ms`);
const bigQuoted = 'value\n' + Array.from({ length: 200_000 }, (_, i) => `"${i}"`).join("\n");
t0 = Date.now();
assert.equal(parseColumn(bigQuoted, 1).length, 200_000);
assert.ok(Date.now() - t0 < 3000, `200k quoted rows took ${Date.now() - t0} ms`);

// blanks are not zeros: Number("") is 0, num("") must not be
assert.ok(Number.isNaN(num("")) && Number.isNaN(num("  ")) && Number.isNaN(num(undefined)));
assert.equal(num(" 3.5 "), 3.5);

// digits batch: CSV, CSV with header, JSON object, JSON list
assert.equal(parseImages(`${row(0)}\n${row(16)}`).length, 2);
assert.equal(parseImages(`${Array.from({ length: 64 }, (_, i) => `p${i}`).join(",")}\n${row(1)}`).length, 1);  // header skipped
assert.deepEqual(parseImages(JSON.stringify({ images: [Array(64).fill(2)] })), [Array(64).fill(2)]);
assert.equal(parseImages(JSON.stringify([Array(64).fill(2)])).length, 1);
throws(() => parseImages(`${row(0)}\n${row(0).replace(/^0/, "")}`), "Image 2");  // blank cell in row 2: an error, not a 0
throws(() => parseImages(`${row(0).replace(/^0/, "")}\n${row(0)}`), "Image 1");  // blank in the first row: not taken for a header
throws(() => parseImages(row(17)), "0 to 16");
throws(() => parseImages(Array(63).fill(0).join(",")), "exactly 64");
throws(() => parseImages(`{"images": [`), "isn't valid JSON");
throws(() => parseImages(JSON.stringify({ images: [Array(64).fill(true)] })), "Image 1");  // true is not a number
throws(() => parseImages(Array(1001).fill(row(0)).join("\n")), "Up to 1,000");
throws(() => parseImages("  "), "No images");

// delivery batch: any column order, extra columns ignored, blanks refused
assert.deepEqual(parseTrips("hour,id,distance_km,traffic\n3,a,5,0\n17.5,b,10,1"),
  [{ distance_km: 5, traffic: 0, hour: 3 }, { distance_km: 10, traffic: 1, hour: 17.5 }]);
throws(() => parseTrips("distance_km,traffic,hour\n5,,3"), "Line 2: traffic is blank");
throws(() => parseTrips("distance_km,traffic\n5,0"), "must name the columns");
throws(() => parseTrips("distance_km,traffic,hour"), "No trips");
throws(() => parseTrips("distance_km,traffic,hour\n" + Array(1001).fill("5,0,3").join("\n")), "Up to 1,000");

// anomaly values and CSV columns
assert.deepEqual(parseValues("1, 2;3\n4  5"), [1, 2, 3, 4, 5]);
throws(() => parseValues("1, x, 3"), "Value 2");
assert.deepEqual(parseColumn("ts,latency\n1,10\n2,\n3,30", 2), [10, 30]);  // header and blank skipped, never 0
assert.deepEqual(parseColumn("5\n6", 0), [5, 6]);                         // column below 1 means the first

// window cap: always smaller than the number of values, at most 500, at least the slider's 2
assert.equal(windowCap(400), 399);
assert.equal(windowCap(10_000), 500);
assert.equal(windowCap(3), 2);

// decimate: short series whole; long ones keep every bucket's min and max, so a lone spike survives
assert.deepEqual(decimate([5, 6, 7]), [[0, 5], [1, 6], [2, 7]]);
const long = Array(1_000_000).fill(100);
long[123_457] = 900;   // between any two stride samples of step 500
long[777_777] = -50;
const pts = decimate(long);
assert.ok(pts.length <= 2000, "at most 2 points per bucket");
assert.ok(pts.some(([i, v]) => i === 123_457 && v === 900), "spike kept");
assert.ok(pts.some(([i, v]) => i === 777_777 && v === -50), "drop kept");
assert.ok(pts.every(([i], k) => k === 0 || i > pts[k - 1][0]), "points in index order");
assert.deepEqual(extent(long), [-50, 900]);   // no RangeError on 1M values, unlike Math.min(...xs)

// ticks: round steps inside the range
assert.deepEqual(ticks(0, 120, 4), [0, 50, 100]);
assert.deepEqual(ticks(0, 24, 6), [0, 5, 10, 15, 20]);
assert.deepEqual(ticks(-1.3, 1.3, 4), [-1, 0, 1]);          // raw step 0.65 rounds up to 1

// glossary markdown runs
assert.deepEqual(inlineRuns("**Vector**: a list, `[5, 2]`."), [["strong", "Vector"], ["text", ": a list, "], ["code", "[5, 2]"], ["text", "."]]);
assert.deepEqual(inlineRuns("a ** b"), [["text", "a ** b"]]);

// CSP (default-src 'self') blocks style="" attributes: none in the page, none built in JS
assert.ok(!/style="/.test(readFileSync("ui/index.html", "utf8")), "inline style attribute in index.html");
for (const f of ["ui/app.js", "ui/pages.js"]) {
  assert.ok(!/style: [`"']/.test(readFileSync(f, "utf8")), `style string in ${f}: pass an object, set through CSSOM`);
  assert.ok(!/innerHTML/.test(readFileSync(f, "utf8")), `innerHTML in ${f}: model output must go in as text`);
}

console.log("ok");
