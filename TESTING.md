# Testing

## 1. What is tested and how

| Level | What | Where |
|---|---|---|
| Unit tests | Cleaning, weekly totals, features, forecasting, reorder rules, cost, simulation, uploads | `tests/test_forecasting.py` |
| App smoke tests | Every page runs; sales and stock uploads work; bad files are refused; charts get the right data | `tests/test_app_smoke.py` |
| Animation tests | Charts move smoothly, loop and have no Play/Pause buttons | `tests/test_animations.py` |
| Model evaluation | Hold-out test weeks, validation weeks, walk-forward back-test | Testing and Model Results pages |
| Live self-checks | Rules that must hold on the data being shown | Testing page |
| Manual UI test | Looking at every page in the browser | checklist in section 4 |

Run all automated tests with `pytest`. They also run automatically on GitHub after every push.

## 2. Automated test cases

| Area | Test | What it proves |
|---|---|---|
| Cleaning | returns, free items and postage removed | only real sales are counted |
| Cleaning | missing columns rejected | clear error for a wrong file |
| Weekly totals | sums are right, empty weeks become 0, weeks end Sunday | weekly data is correct |
| Validation | short, negative, missing, non-consecutive, non-date history rejected | bad data cannot reach the model |
| Features | built from earlier weeks only | no peeking at the answer |
| Leakage | changing the current week does not change its features | no data leakage |
| Leakage | changing the last real week does not change any test-week prediction | test weeks are truly unseen |
| Leakage | back-test prediction for a week does not change if that week and later weeks are altered | walk-forward is honest |
| Forecast | low <= expected <= high, never negative, same result every run | stable, sensible output |
| Forecast | new data changes the forecast | the model really uses the data |
| Cost | known values (short units x 2.0, extra units x 0.5) | cost formula is right |
| Reorder | worked example: 100 expected, 150 high, stock 200 gives order 71 and OK | formula is right |
| Reorder | alert levels HIGH / MEDIUM / OK and money at risk | alert logic is right |
| Reorder | more stock never needs a bigger order; longer delivery or higher demand never a smaller one | logic is consistent |
| Simulation | stock never negative, lost sales never above demand, same seed gives same result | simulator is sound |
| Uploads | valid file, any header case, bad rows reported, incomplete week dropped | upload parsing |
| Uploads | gaps in weeks refused, overlapping weeks replaced, new weeks added | history merging |
| Uploads | stock file: valid, negative, text, unknown code, missing column | stock parsing |
| App | all 10 pages run without errors | no crashes |
| App | uploading sales updates history and every page; bad file and gap are refused with a message | the update feature works |
| App | uploading stock changes the reorder plan | stock feature works |
| Animation | line is redrawn about 60 times a second and the head glides between weeks | smooth, not jumpy |
| Animation | forecast point appears after the line, then everything restarts | loop works |
| Animation | bars send every frame in order with a gliding transition, then loop | smooth bar race |
| Animation | bar values are sent as flat lists and dates as strings plotly can read | bars are drawn, date axis shows dates |
| Animation | no Play, Pause or slider in any chart | nothing to click |
| Animation | missing plotly.js shows a message, not a crash | safe failure |
| Real data | the real `history.csv` runs end to end (skipped if the file is absent) | works on project data |

## 3. Result of the last run

Run in the build environment: **66 passed, 1 skipped** (the skipped test needs the real `history.csv`).

To check that the tests can fail, five bugs were added on purpose and each was caught:
a feature using the current week, a test model trained on test weeks, a back-test peeking at
the answer, the safety stock removed, the week-gap check removed, a line that jumped a whole week
at a time, an animation that never loops, bars that snapped instead of gliding, and a forecast
point that never appeared. Two real bugs that reached the first deployed version (bars not drawn because their values were wrapped
in an extra list, and dates sent as plain numbers) were added back afterwards and are now caught too:
the plotly.js stand-in checks the shape of every value sent to it. (A jumping-line test also slipped
through at first and was tightened until it was caught.)

**Not covered by these runs, so please run them yourself:**
- The real `xgboost` library. The build environment did not have it, so a scikit-learn gradient
  boosting model with the same settings stood in. Running `pytest` on your side uses XGBoost.
- The real `history.csv`, real Streamlit and real Plotly rendering. The smoke tests replace Streamlit
  and Plotly with simple stand-ins, so they check the app's Python and data flow, not how it looks.
- The animation tests run the page's JavaScript in Chromium with a recording stand-in for plotly.js
  (the real library is downloaded from the internet). They measured about 60 chart updates per second
  while a line is drawn. How the real chart looks, and how smooth it feels on your screen, must be
  checked by eye (manual checklist). They need Playwright and are skipped if it is not installed.

## 4. Manual UI checklist (fill in the Result column)

| # | Step | Expected | Result |
|---|---|---|---|
| 1 | Open the app | Overview shows 4 cards and the moving data-flow diagram | |
| 1b | Look at every animated chart | No Play, Pause or slider buttons anywhere | |
| 2 | Forecast: just watch | Line draws itself smoothly, then a dotted line reaches the forecast point with its range; then it restarts | |
| 3 | Forecast: set stock to 100 for a product (sidebar) | Alert turns HIGH | |
| 4 | Reorder Plan: raise delivery time to 4 weeks | Order quantities increase | |
| 5 | Reorder Plan: Download plan | CSV file downloads | |
| 6 | Sales Insights: watch both charts | Line draws itself; month bars glide and the month name changes | |
| 7 | Compare: choose two products | Two columns, drawing line, gliding totals | |
| 8 | Simulator: watch | Bars glide week by week and repeat | |
| 9 | Update Data: download practice sales file, upload it, Apply | Message "Added 2 new week(s)"; sidebar date moves forward | |
| 10 | Update Data: upload a wrong file | Red message, data unchanged | |
| 11 | Update Data: upload practice stock file, Apply | Stock boxes in the sidebar change | |
| 12 | Update Data: Reset | Back to the original date | |
| 13 | Replay: move the slider | Table and chart change; "inside range" column filled | |
| 14 | Testing: open | All self-checks show pass; back-test table and chart appear | |
| 15 | Model Results: open | Cost cards and table appear | |
| 16 | Resize to a phone width | Nothing overlaps badly | |

## 5. What the tests cannot prove

The forecasts are only as good as one year of data from one retailer. Passing tests show that the
code does what it says, not that the shop will earn more.
