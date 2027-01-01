# UI: one page to use every endpoint

A browser UI for the API in `api/`. Every feature the server has, usable without curl or `/docs`.
Served by the API itself at `/ui`. No build step, no framework, no npm.

## Status (2026-12-28)

| Part | Done | Left |
|---|---|---|
| Steps | 11 of 12 | Step 10: check in a real browser; step 12's browser checks |
| Done-when checks | 3 of 4 | 360 px, keyboard-only and reduced-motion check in a browser |
| Enhancements (see [the list at the end](#enhancements)) | 6 built beyond the plan, all 6 reviewed and tested; 7 open items done (JS check, chart resize, spike-safe line, big anomaly input, quoted CSV, photo digits, model retrain); drawn-digit bugs and drawing lag fixed | 6 open: 1 owed check, 1 known limit, 4 features |

Run it: start the API, open http://127.0.0.1:8000/ui/, paste the key on Connect.

## Brief

| | |
|---|---|
| Subject | A lab bench for seven small models built from scratch: digits, delivery time, anomalies, glossary search, recommendations, a tiny language model |
| Audience | Whoever runs this repo: the author, a reviewer, a teammate holding an API key |
| Primary job | Change an input, see the model's answer at once, and see *why* it answered (probabilities, scores, flagged points) |
| Not its job | Accounts, saved history, admin. The API key is the login; the server stores nothing |

Done when:
- [x] Every endpoint in `theories/api.md` is reachable from the UI, including both batch endpoints.
- [x] Every error status (401, 404, 413, 422, 429, 503) shows a plain message and the `X-Request-ID`.
- [ ] Works at 360 px wide, by keyboard alone, and with reduced motion on.
- [x] `python3 -m tests.test_api` still prints `ok`, with a check that `/ui` loads without a key and that the API still refuses one.

## Features, mapped to the UI

| Page | Endpoints | Inputs | What it shows |
|---|---|---|---|
| Connect | `/health`, `/version` | API key (password field) | Server online, git SHA, a hash per model file |
| Digits | `/classify`, `/classify/batch` | A 256 px canvas you draw on (converted like a photo), a photo, sample digit, clear. The 8×8 grid shows what the model gets and can be edited by keyboard | Bars for 0..9, the winning digit, an "unsure" flag below 0.9. Batch: a file of images, a results table, CSV download |
| Delivery | `/delivery`, `/delivery/batch` | Sliders: km 0.5..15, traffic 0..1, hour 0..23:45 in 15 min steps | Minutes, live. A minutes-by-hour curve for the current km and traffic (one batch call of 96 rows), which shows the known rush-hour gap. Batch: CSV in, CSV out |
| Delivery v2 | `/delivery/v2`, `/delivery/v2/batch` | Sliders: km 0.5..15, hour 0..23:45, weight 0.1..30 kg with a "Weight not known" checkbox (sends `null`). Dropdowns: zone (6 + unknown), day (Mon..Sun, starts on today). Radios: payment card / cash / wallet | Minutes, live. A minutes-by-hour curve for every input but hour (one batch call of 96 rows): the centre peaks at 8:00 and 17:30, the suburbs stay flat. Batch: CSV `distance_km,zone,hour,weekday,weight_kg,payment` (blank weight allowed) in, CSV with `minutes` out |
| Anomaly | `/anomaly` | Paste numbers, upload a CSV column, or make sample data. Sliders: `window`, `k` | Line chart with flagged points in red, count, table of index and value |
| Search | `/search` | Question, `k` 1..20 | Ranked hits: term, section, score bar, the full entry. A note when the best score is under 0.3 (nothing in the glossary matches) |
| Recommend | `/recommend`, `/recommend/similar` | User id 0..1999, or "new user" | Ranked items with predicted rating. Click an item: items like it. Keeps a trail, so you can walk from item to item and back |
| Generate | `/generate` | Prompt, length, temperature, seed | The prompt in ink, the new text in plotter blue. "Same seed again" proves it repeats |

## Architecture (frontend engineer view)

### Stack

| Choice | Why | Ceiling |
|---|---|---|
| Plain HTML, CSS, ES modules | Seven forms and some charts. A framework and a bundler would outweigh the app | A second developer or 20+ pages: move to Vite + a framework |
| Hash routes (`#/digits`) | Works on any static mount, no server routes to add | None that matters here |
| Charts as hand-drawn SVG | Bars, one line chart, one curve. A chart library is 100+ KB for that | Zoom, pan, 100k+ points: canvas or a library |
| Served by FastAPI `StaticFiles` at `/ui` | Same origin as the API, so no CORS. nginx already proxies `/` to `api` | A CDN: add CORS for that origin only |

### Files

```
ui/
  index.html     shell: sidebar, one <main>, one <template> per page
  app.css        design tokens, layout, components
  app.js         router, api() helper, key handling, error panel
  pages.js       one function per page: render + wire inputs
  logic.js       pure logic, no DOM: file and value parsing, chart ticks, window cap (tested by tests/test_ui.mjs)
  package.json   {"type": "module"}, only so node can import logic.js in the test
  fonts/         self-hosted woff2 (no request to a font CDN, works offline, nothing leaked)
```

### Data flow

```
input event -> debounce -> abort previous request -> api(path, body) -> render result
                                                         -> or render error panel
```

- `api()` is the only place that calls `fetch`. It adds `X-API-Key` and a fresh `X-Request-ID`, and turns every non-2xx into one error shape: `{status, message, fields, requestId}`.
- Debounce per page: 80 ms on the draw pad, 150 ms on the delivery sliders, 250 ms for anomalies (the textarea is typed into). Live inputs use `AbortController`, so a slow answer never paints over a newer one, and dragging stays under nginx's 20 requests/s.
- No state library. Each page holds its state in its own closure. The only shared state is the key.

### Security

| Rule | How |
|---|---|
| The key stays out of URLs, logs and disk | `sessionStorage`, gone when the tab closes. Sent only as the `X-API-Key` header |
| `/ui` needs no key, everything else still does | `guard` lets paths starting with `/ui` through. The pages hold no data |
| Inline styles | CSP blocks `style=""` attributes too, so bar widths are set through CSSOM (`node.style.setProperty`), which CSP allows |
| No XSS from model output | Every model string (generated text, glossary entries) goes in with `textContent`, never `innerHTML` |
| Nothing from other origins | `Content-Security-Policy: default-src 'self'` on `/ui`: no inline script, no CDN |
| Uploads stay local | Files are read in the browser (`file.text()`), validated, and only the numbers are posted. Text columns are parsed but never sent |

### Errors

| Status | Message the user sees |
|---|---|
| network | Can't reach the server. Check that it's running and that this page came from it |
| 401 | The key was refused. Paste it again on Connect |
| 404 | `/recommend`: that id doesn't exist (the server's own message). Other paths: this server doesn't serve this endpoint (`ROUTES`) |
| 413 | File too big for one request (32 MB). Split it |
| 422 | Which field and why, from `detail[].loc` and `msg`, listed in the error panel. The field itself gets a red border (`aria-invalid`) |
| 429 / 503 | Server busy. Retrying in a moment (one retry after 1 s, then show it) |

Every error shows its request id, with a copy button: it's what `grep` finds in the access log.

## Design system

Followed the frontend-design skill: plan tokens, check them against generic defaults, then build.

### Direction

Engineering graph paper. The repo is maths you check by hand, so the UI looks like the paper you'd check it on: a faint grid, ink for what you typed, plotter blue for what the model said, red only for what needs attention.

### Colour

| Token | Hex | Use |
|---|---|---|
| `--paper` | `#E6ECEF` | page background |
| `--grid` | `#C9D4DA` | grid lines, borders |
| `--ink` | `#16243F` | text, user input |
| `--graphite` | `#5A6570` | secondary text, axes |
| `--plot` | `#2340D9` | everything the model returns: bars, curves, generated text, focus ring |
| `--signal` | `#D3263A` | anomalies, "unsure", errors. Never decoration |

Contrast: ink on paper about 13:1, graphite on paper about 5:1, plot on paper about 6:1. All pass WCAG AA for text.

### Type

| Face | Role |
|---|---|
| Instrument Sans (variable) | Interface and numbers, with `font-variant-numeric: tabular-nums` so columns line up |
| Newsreader (variable) | Long reading text only: glossary entries and generated text. Serif body gets more line height (1.6 vs 1.45) |

Scale 1.25 from 16 px: 13, 16, 20, 25, 31. Page titles at 31 px, weight 600, tight tracking. Sentence case everywhere. No all-caps labels, no monospace labels.

### Layout

```
+------------+------------------------------------------+
| ai-lab     |  Digits                                  |
| ● online   |  Draw a digit. Ink is high, blank is 0.  |
|            |                                          |
| Connect    |  +----------+     0 ▏                    |
| Digits     |  |  8 × 8   |     3 ██████████████ 0.999 |
| Delivery   |  |  pad     |     8 ▎                    |
| Anomaly    |  +----------+     ...                    |
| Search     |  Clear  Sample                           |
| Recommend  |  ---------------------------------------  |
| Generate   |  Many images at once                     |
|            |  [ choose a file ]                       |
+------------+------------------------------------------+
```

- Sidebar of 200 px, content left-aligned to the grid, max 960 px wide. Under 720 px the sidebar becomes a top bar that scrolls sideways.
- Input on the left, the model's answer on the right. Stacked on mobile: input first.
- Spacing on an 8 px grid, the same grid drawn on the paper, so everything sits on a line.
- Surfaces: plain areas on the paper, separated by space and one hairline. A raised white sheet only for the draw pad and charts, the things you work on.

### The one bold element

Live answers. No Submit button on the live pages: drag a slider or draw a stroke and the plot redraws. Each new answer animates once (bars grow in 120 ms, the curve draws in 200 ms). That is the only motion, and it's off under `prefers-reduced-motion`.

### Checked against the defaults

| First idea | Why it was generic | Changed to |
|---|---|---|
| Dark dashboard with cards and one neon accent | Any "AI tool" gets this look | Graph paper, which comes from the subject |
| Monospace numbers | A common tell, and harder to read | Tabular figures in the sans |
| A card per result, shadow on each | The SaaS kit | Rows on the paper, hairlines, white only for work surfaces |
| "Submit" buttons | Says nothing | Live updates, and verbs where a button is needed: "Find entries", "Write text", "Run file" |
| Numbered sections (01, 02...) | The pages aren't a sequence | Plain names in the sidebar |

### Writing

- Name things by what they do: "Delivery time", not "/delivery". The path is shown small, for people who want the API.
- Errors say what happened and what to do, no apology.
- Empty states invite action: "Draw a digit to see what the model thinks it is."

## Bug: drawn digits read wrong (fixed)

Reported 2026-12-28: a 0 drawn as a flat oval across the top of the 8×8 pad came back as 7, 98.1% sure.

Why:
1. The pad sent the drawing as drawn. Training digits fill all 8 rows, sit centred and are 5 to 6 columns wide, because they were written large and then cropped, scaled and centred at 32×32 before being counted down to 8×8. A drawing in 4 rows at the top, edge to edge, is nothing the model has seen.
2. Softmax always shares 100% across the ten digits, so on unfamiliar input it can be confidently wrong. `unsure` only fires below 0.9.

Fixed: the pad is now a 256 px canvas, and each stroke goes through `photoToPixels()`, the same preparation as photos and the training scans: crop, squeeze anything wider than 0.8 × its height, scale to full height, centre, 32×32, count 4×4 blocks. The 8×8 grid below the canvas shows what the model gets and stays editable by keyboard.

Measured with the running model on the 360 unseen test digits, drawn the ways people draw on a square pad:

| What's sent to the model | Big, centred | Small, in a corner | Flat and wide | Overall |
|---|---|---|---|---|
| Before: the drawing counted straight to 8×8 | 74% | 6% | 12% | 31% |
| After: prepared like training | 93% | 92% | 88% | 91% |

Drawn with the UI's 18 px brush, at three sizes and any position: 84%. A tall 0 reads as 0 at any size, place or brush width (96 to 100%).

Then still wrong: a round or flat 0 read as 3, and (second report) an open-looped 6 read as 3, 89% sure. Tuning the preparation further did nothing (every setting 82 to 84% on brush-drawn digits): the model had learned each digit one tidy way from 1,437 scans. Squeezing harder (0.6) fixed the 0s but altered digits that already look right, so it wasn't done.

Fixed in the model: `apps/classify.py` now trains on the originals plus 9 varied copies of each (rotated, stretched, slanted, thicker or thinner), each prepared exactly as the UI prepares a drawing. `64 → 64 → 10`, 3,000 steps. With the running model:

| Test (unseen digits) | First model | Retrained |
|---|---|---|
| Clean scans | 98.3% | 98.3% |
| Drawn small, off-centre, flat | 91% | 97% |
| Drawn with the UI's 18 px brush | 84% | 89% |
| Blurred, rotated photos | 92% | 97% |
| Font digits | 66% | 85% |
| Round and flat 0s (12) | 50% | 100% |
| First report (flat 0) | 3 or 5 | 0, 95 to 98% |
| Second report (open 6) | 3, 70% | 6, 100% |

`apps/classify.py` asserts 97%+ on clean scans and 90%+ on varied copies of the unseen digits before it saves.

### Third report: 8 read as 9, a square 0 as 3, a 4 as 9

Not the code: the browser was talking to a server still running the first model. That server ran with `--reload`, restarted at 18:23:24 when `apps/classify.py` was saved, and loaded the weights on disk then. The retrained weights were saved 51 s later, and `--reload` only watches `.py` files, so it kept the old ones. The same three drawings, rebuilt from the screenshots: first model 8 (47%), 3, 9, exactly as reported; retrained model 8 (99%), 0 (80%), 4 (82%).

Fixed: the dev command is now `uvicorn api.main:app --reload --reload-include '*.npz'`, which restarts when weights change (checked: touching `classify_weights.npz` reloads). To tell which model a server runs, compare `classify_weights.npz` on the Connect page with the `/version` of another server; the retrained one is `1d28939fa10f`.

Also tried: thickening strokes to the training width (training strokes average 6.6 of 32 cells, the 18 px brush on a full-height digit is 2.5). With the retrained model it changed brush-drawn accuracy by 5 of 1,080 and photos by -3 of 360, so it was taken out again.

### Lag (second report)

The drawing answered about 350 ms after the pen stopped, and not at all while drawing: every move restarted a 60 ms wait, then another 80 ms wait before asking the model, then a 200 ms bar animation. The conversion itself takes about 5 ms. Now: convert at most every 100 ms while drawing and at once when the pen lifts, ask the model straight away (an older request is aborted), skip the request when the 8×8 image didn't change, bars animate in 120 ms, and strokes use every pointer sample (`getCoalescedEvents`) so fast lines stay smooth.

## Accessibility

- Every control is a real `<button>`, `<input>` or `<label>`. Sliders are `<input type="range">` with the value in an `<output>`.
- Drawing is on a canvas (pointer, pen or touch; right-click or Alt erases). The keyboard way in is the 8×8 grid of 64 buttons under it: Tab in, arrow keys move, Space or Enter toggles a cell.
- Results live in `aria-live="polite"` regions, so a screen reader hears "digit 3, 99.9%".
- Visible focus ring in `--plot`, 2 px, offset 2 px. Colour is never the only signal: flagged points are also larger and listed in a table, "unsure" is also a word.

## Steps

1. [x] Serve `ui/` at `/ui` (StaticFiles), let `/ui` through `guard`, add CSP, copy `ui/` into the Docker image. Test: `/ui/` is 200 without a key, `/anomaly` is still 401.
2. [x] Shell: tokens, fonts, sidebar, router, `api()`, error panel, Connect page with `/health` and `/version`.
3. [x] Digits: draw pad, bars, unsure flag, sample.
4. [x] Delivery: sliders, live minutes, hour curve from `/delivery/batch`.
5. [x] Anomaly: paste, upload, sample data, chart, table.
6. [x] Search: question, results, low-score note.
7. [x] Recommend: user or new user, items, similar trail.
8. [x] Generate: prompt, controls, output, same-seed button.
9. [x] Batch files for Digits and Delivery: parse, run, table, CSV download.
10. [ ] Polish: 360 px, keyboard pass, reduced motion, screenshot review in a browser. Built in CSS and JS (mobile layout, roving focus, `prefers-reduced-motion`); the visual review in a real browser is still to do.
11. [x] Docs: README row, `theories/api.md` section, tests pass.
12. [x] Delivery v2 (see `delivery_time_predictor_plan.md`): `parseOrders()`, `fromLink()` for selects, radios and checkboxes, the `page-delivery_v2` template, live minutes, hour curve from `/delivery/v2/batch`, link, recent runs, CSV batch. The plan's browser checks (link in a new tab, server stopped, CSV upload, both colour modes) are still to do.

## Enhancements

### Built beyond the plan (6)

Reviewed on 2026-12-28. Two had bugs, now fixed: blank CSV cells were read as `0` (`Number("")` is 0), and the seed was only shown as a faint placeholder. All six are covered by `tests/test_ui.mjs` or `tests/test_api.py`.

| What | Why |
|---|---|
| Bar widths set through CSSOM, not `style=""` | The CSP blocks inline style attributes; caught before release. Test: no `style="` in the page, no style strings or `innerHTML` in the JS |
| Text generator always sends a seed (random when left blank) and shows it | "Same seed again" can repeat any run, not only seeded ones. Fixed: the seed is now a line under the text, not a faint placeholder |
| Batch files checked in the browser first (64 values from 0 to 16, header names, at most 1,000 rows) | Errors point at the image or line number, before anything is posted. Fixed: a blank cell is an error, not a silent `0`; a broken JSON file says so in plain words; a first row with a blank is data, not a header. Same blank-cell fix for the anomaly CSV column. 17 checks |
| Anomaly window slider capped at the number of values minus 1 | The server refuses a window that size anyway; the slider can't reach it. `windowCap()`, 3 checks |
| Pages run once on open: delivery at 5 km, anomalies on sample data, picks for user 0 | The first screen shows a working answer, not an empty form |
| Test: `/uix` and `/ui/../version` still `401` | Proves the open `/ui` path can't be used to skip the key |

### Open (12)

Owed checks, do first:

1. [ ] **Browser review** (step 10): open each page at 360 px and at desktop width, go through it by keyboard only, turn on reduced motion, take screenshots and fix what looks off.
2. [x] **One runnable check for the JS logic**: `tests/test_ui.mjs`, about 35 asserts on `ui/logic.js` (parsers, ticks, window cap, markdown runs) plus the CSP rules. Runs in CI after the API tests.

Known limits, fix when they bite:

3. [x] Charts redraw when their width changes (window resize, phone rotation): one `ResizeObserver` in `plot()` keeps each chart's last data and redraws only if the width changed.
4. [x] Anomaly line keeps the min and max of each of 1,000 buckets (`decimate()` in `logic.js`), so a single-point spike shows even in 1,000,000 values. Also fixed: the y range used `Math.min(...)` over every flagged point, which throws `RangeError` past about 100k of them; it's one loop now (`extent()`). New limit: at most 5,000 flagged dots on the chart (the count and table have all of them), so a low `k` on a huge series can't make a million SVG nodes.
5. [x] A loaded file, or a paste over 200 KB (about 10,000 values), stays in memory; the box shows a one-line summary ("1,000,000 values from latency.csv, column 2"). Typing in the box goes back to typed values. Typed values are parsed once per edit, not on every slider move. Changing the column re-reads the same file. Over 1,000,000 values is refused before posting, with the count.
6. [x] `parseCsv()` follows RFC 4180: quoted fields with commas, `""` for a quote, new lines inside quotes, CRLF, and Excel's BOM (which broke the `distance_km` header name). A missing closing quote is an error. Files without quotes take a plain-split fast path, so a 1,000,000-row column stays quick.
7. [x] 422 messages now go under their own field (red, inside the label so a screen reader reads them with the field name), and the field gets `aria-invalid`. The panel then says "See the marked fields" and keeps the request id. Messages with no field on the page (a batch row, the body as a whole) stay listed in the panel as before. `clearError()` removes them on the next run. Also fixed: the lookup matched the `<output>` beside a slider before its input, so slider fields never got marked; and the delivery page didn't clear the marks. Checked against the real server on search, generate and a digits batch.

Features, build when asked:

8. [x] Photo to 8×8 for Digits: "Use a photo" on the Digits page. The browser decodes it (`createImageBitmap`, since a `blob:` image URL would break the CSP), shrinks it to 256 px on a canvas and turns it grayscale. `photoToPixels()` in `logic.js` then rebuilds the image the way the training scans were made (UCI optdigits): background from the border (so dark-on-light and light-on-dark both work), ink mask, square crop around the ink, 32×32 on/off cells, thin pen strokes thickened until 250 of 1,024 cells are on (training digits average ~310), then ink cells per 4×4 block, 0..16. The result goes on the pad, so it can be checked and fixed by hand.
   Measured with the running model: the 360 unseen test digits, turned into blurred, rotated, noisy photos, 92% right (98.3% on the clean scans); 97% after the retrain. Digits typed in 8 system fonts: 66% (62% before the wide-digit squeeze); 85% after the retrain. `unsure` caught most of the misses. Ceiling: one global background level, so a shadow across the photo reads as ink (`ponytail:` note: adaptive threshold if that bites).
9. [x] Shareable links: after each run the page writes its inputs into the hash (`#/search?question=...&k=5`), so the address bar can be sent. `history.replaceState`, so a dragged slider adds no history entries and the page isn't rebuilt. Opening a link fills the inputs and runs: search (question, k), delivery (the 3 sliders), delivery v2 (distance_km, zone, hour, weekday, weight_kg, payment, and `weight_unknown=1` in place of a weight, since `hashFor()` drops nulls), recommend (user or `new`, n, the open item), generate (prompt, length, temperature, seed: same text again). `parseHash()` / `hashFor()` in `logic.js`, 8 checks. Left out: anomaly (the values are the input and don't fit a URL) and digits.
   Found doing this: Generate always sent `temperature: 0` and got a 422, because `form.temperature` also matched the `<output name="temperature">`. Now reads the slider by `input[name=...]`.
10. [x] Saved history: each run of search, delivery, delivery v2, recommend and generate goes into `localStorage` (`ai-lab-runs`) as its shareable link plus a one-line result ("12 km, traffic 0.9, 8:00: 79.9 min"). A "Recent runs" list at the foot of the page shows that page's last 10, newest first; opening one runs it again, and the one on screen is in bold. A repeat moves to the top instead of showing twice. Saved once the inputs rest 1 s, so a dragged slider keeps its last stop, not every step. "Clear" empties that page's list. The API key is never stored there (it stays in `sessionStorage`). `remember()` in `logic.js`, 5 checks. Storage off or full: no history, nothing breaks.
11. [x] Colours: three themes, picked under "Colours" in the sidebar (a row under the nav on phones). White and Dark: each colour token is one `light-dark(white, dark)` value, so with nothing picked the page follows the system setting (`color-scheme: light dark`) and form controls and scrollbars match. Teal and pink: one `[data-theme="teal"]` block, light pink paper, deep teal ink, teal plot. A pick is saved in `localStorage` (`ai-lab-theme`). Every text colour is at least 4.5:1 on the paper and on the sheets, in all three. The old blue-grey paper `#E6ECEF` is now plain white. The drawing canvas on Digits stays white with dark ink in every theme, since that is what the model reads. Known limit (`ponytail:` note): a pick that differs from the system flashes once on load, because the theme is set from the deferred module. Also fixed: `button:hover` was a fixed navy; it is mixed from `--ink` now. Search results' inner bullet lists no longer get the divider lines (`.hits > li`).
12. [x] Login: one password for the UI, its hash in the env. See "Plan: password login" below. Still open there: step 5, the nginx limit on `/login`.
13. [x] Retrained the digit model on varied copies of the training digits. Round and flat 0s and open 6s read right; clean accuracy unchanged at 98.3%. New `/version` hash for `classify_weights.npz`. See the bug section above.

## Plan: password login (item 12)

Built, except step 5 (nginx limit on `/login`). One password, its hash in the env; no accounts, no database, no reset, no server-side sessions.

A hash can't be decrypted. At login the server hashes the typed password again with the salt stored in the hash and checks the two match. To change the password, make a new hash and replace the env line.

1. [x] **Make a hash**: `python3 -m api.core.password` asks for the password twice (`getpass`, not shown; 12 characters or more) and prints one line, `scrypt:16384:8:1:<salt>:<hash>`. `:` not `$` between the parts: docker compose and shells expand `$` inside `.env` values. Put it in `.env` as `UI_PASSWORD_HASH=...`. `hashlib.scrypt` is stdlib (no new dependency) and slow on purpose, so offline guessing is expensive.
2. [x] **Config** (`api/core/config.py`): `UI_PASSWORD_HASH` is optional. Unset: no login, the UI uses the API key as now. Set but malformed: the server doesn't start (fail closed, like a short key).
3. [x] **`POST /login {password}`** (open path only when the hash is set; otherwise not served). Password 1 to 200 characters, else 422. scrypt the password, `secrets.compare_digest` against the hash. Wrong: 401. Right: a session token, expiry plus HMAC signature, 12 hours. Stateless, so it works across workers and the separate search container. The HMAC secret is derived from `UI_PASSWORD_HASH`, so changing the password also logs every session out.
4. [x] **`guard`** (and `require_key`, so `/docs` shows a Bearer option too) (`api/core/security.py`): accepts `X-API-Key` as now, or `Authorization: Bearer <token>`. Expired or altered token: 401. Logged as client `ui`.
5. [ ] **nginx**: a tighter limit on `/login` only, about 5 a minute per IP, against guessing.
6. [x] **UI, Connect page**: a password field is the main way in; the API key field moves under "Use an API key instead". The token goes in `sessionStorage` like the key, so it's gone when the tab closes. An expired token sends the user back to Connect with "Session ended, log in again". A "Log out" button.
7. [x] **Tests** (`tests/test_api.py`), server side done: right password gets a token, wrong gets 401, the token opens the model routes, an expired or altered token gets 401, no hash set means `/login` is 404 and the key still works, the hash tool's output verifies its own password.
8. [x] **Docs**: `UI_PASSWORD_HASH` passed through in `docker-compose.yml`, a short README section, item 12 ticked.

Built with the defaults: the key stays as a fallback on the Connect page, sessions last 12 hours.

How the UI side ended up: the token and the key share `sessionStorage`, one at a time (setting one clears the other). `api()` sends `Authorization: Bearer` for a token, `X-API-Key` for a key, nothing to `/health` and `/login`. A token refused anywhere clears it, sets the status to "Session ended" and opens Connect, which says "Session ended, log in again." once. A server without `UI_PASSWORD_HASH` answers `/login` with 404 (it's an open path either way), so the page says "no password login here" and opens the key form, instead of "Wrong password". Checked in Chrome against two servers, one with a hash and one without: wrong password, right password, a model page with the token, an altered token sent back to Connect, Log out, and the key on the server with no hash.
