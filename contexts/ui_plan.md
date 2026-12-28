# UI: one page to use every endpoint

A browser UI for the API in `api/`. Every feature the server has, usable without curl or `/docs`.
Served by the API itself at `/ui`. No build step, no framework, no npm.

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
| Digits | `/classify`, `/classify/batch` | 8×8 pad you draw on, sample digit, clear | Bars for 0..9, the winning digit, an "unsure" flag below 0.9. Batch: a file of images, a results table, CSV download |
| Delivery | `/delivery`, `/delivery/batch` | Sliders: km 0.5..15, traffic 0..1, hour 0..24 | Minutes, live. A minutes-by-hour curve for the current km and traffic (one batch call of 96 rows), which shows the known rush-hour gap. Batch: CSV in, CSV out |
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
  fonts/         self-hosted woff2 (no request to a font CDN, works offline, nothing leaked)
```

### Data flow

```
input event -> debounce 150 ms -> abort previous request -> api(path, body) -> render result
                                                         -> or render error panel
```

- `api()` is the only place that calls `fetch`. It adds `X-API-Key` and a fresh `X-Request-ID`, and turns every non-2xx into one error shape: `{status, message, fields, requestId}`.
- Live inputs (sliders, the draw pad) debounce and use `AbortController`, so a slow answer never paints over a newer one, and dragging stays under nginx's 20 requests/s.
- No state library. Each page holds its state in its own closure. The only shared state is the key.

### Security

| Rule | How |
|---|---|
| The key stays out of URLs, logs and disk | `sessionStorage`, gone when the tab closes. Sent only as the `X-API-Key` header |
| `/ui` needs no key, everything else still does | `guard` lets paths starting with `/ui` through. The pages hold no data |
| Inline styles | CSP blocks `style=""` attributes too, so bar widths are set through CSSOM (`node.style.setProperty`), which CSP allows |
| No XSS from model output | Every model string (generated text, glossary entries) goes in with `textContent`, never `innerHTML` |
| Nothing from other origins | `Content-Security-Policy: default-src 'self'` on `/ui`: no inline script, no CDN |
| Uploads stay local | Files are read in the browser (`file.text()`), validated, and only the numbers are posted |

### Errors

| Status | Message the user sees |
|---|---|
| network | Can't reach the server. Is `uvicorn` running? |
| 401 | The key was refused. Paste it again on Connect |
| 404 | `/recommend`: that id doesn't exist (the server's own message). Other paths: this server doesn't serve this endpoint (`ROUTES`) |
| 413 | File too big for one request (32 MB). Split it |
| 422 | Which field and why, from `detail[].loc` and `msg`, next to that field |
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

Live answers. No Submit button on the live pages: drag a slider or draw a stroke and the plot redraws. Each new answer animates once (bars grow, the curve draws in, 200 ms). That is the only motion, and it's off under `prefers-reduced-motion`.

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

## Accessibility

- Every control is a real `<button>`, `<input>` or `<label>`. Sliders are `<input type="range">` with the value in an `<output>`.
- The draw pad is a grid of 64 buttons: Tab in, arrow keys move, Space toggles ink. Pointer drag paints, right-click or Alt erases.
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

Skipped: login (the key is enough), saved history (add when runs need comparing), dark mode (add when asked; the tokens make it one block of CSS).
