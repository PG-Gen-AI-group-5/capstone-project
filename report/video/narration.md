# Narration — Agentic Swing-Trade Intelligence walkthrough

Spoken text for `report/video/build/Agentic_Swing_Trade_Walkthrough.mp4`. One `##` section per segment;
the video builder reads the id and the title from the heading and everything below it as the narration.
Every number is taken from the deck's speaker notes, `report/figures/eval/*.csv`, `data/runs/agents_test/metrics.json`
or `config.yaml`. Written for about 8 minutes at the measured pace of the voice (about 105 words a minute,
including sentence pauses), trimmed to 0.45 s at the pauses on the way in.

## S1 — Title
This is Agentic Swing-Trade Intelligence: a multi-agent system that builds explainable three to ten day plans for Nifty 50 stocks. Every plan carries its evidence, citations and a Critic verdict, measured after Indian trading costs.

## S2 — Problem
Swing traders hold Nifty 50 stocks for three to ten days, and what moves them is usually an announcement: results, a board meeting. Price-only models never see it. In our data, only 2 of 45 directional event tests beat a random-day control.

## S3 — Objectives
Six objectives shaped the build: daily plans for up to three Nifty 50 names with entry, stop, target, hold and confidence; evidence retrieved point in time, quoted exactly; and a fair comparison against ARIMA, LSTM, TFT, base rates, setups and buy-and-hold on the same days.

## S4 — Data and the time rule
The data is 125,999 daily price rows, 74,876 announcements, 944 board meetings, 854 corporate actions and 5,625 results filings. The time rule lives in the store, not the prompts: a record informs a forecast only if it was published before the as-of time. The newest price at 08:30 is yesterday's close.

## S5 — Architecture
Five inputs feed one agent desk: features and setups, the catalyst calendar, retrieval over 16,446 documents, event memory over 15,994 announcements, and the price models. Every stage writes Parquet, so any layer can be rebuilt alone.

## S6 — Agent flow
Seven agents run one bounded debate. The Planner picks up to three setups. Bull and Bear argue in parallel, then answer a rebuttal round. The Forecaster chooses among ATR-based stop and target options; it never writes a price level. The Critic applies seven coded rules with at most two revisions.

## S7 — Critic rules and costs
The coded rules run first, so decidable failures are caught before review: evidence dated at or after the forecast, a quote that is not an exact substring, reward-to-risk below 1.5, or confidence above 0.75. Costs are the full NSE stack.

## D1 — Overview
On the Overview, agents_test: 198 trades, a 40.4% win rate, profit factor 0.68, Sharpe -1.47 with a 95% interval from -3.78 to 0.14. Drawdown -19.6%, CAGR -12.1%. The curve plots the agents against every baseline from July 2025, and the table under it is the test-period baseline table.

## D2 — Trade plans
Trade plans filters the 497 plans. Setting the symbol to BHARTIARTL leaves four. The worked example is 29 October: breakout, confidence 0.60, five days, reference 2,090.20, stop 2.5%, target 5.0%, reward-to-risk 2.0, three citations. The card also shows the rationale, the Critic reasons and the catalyst-in-hold flag it kept.

## D3 — Agent trace
Every plan opens to its trace. The Retriever returns eight announcements. Bull and Bear attach exact quotes, then answer the rebuttal: the bear points at RSI 73 near the 52-week high, the bull at the AI partnerships. The Forecaster proposes 0.65, the Critic asks for a revision, and the plan lands at 0.60.

## D4 — Event timeline
The timeline puts announcements on the price. For BHARTIARTL from 1 September to 30 November 2025, red dots are important announcements, the purple diamond is the 3 November board meeting, and green and blue are entries and exits. Price runs from about 1,850 to 2,200 rupees.

## D5 — Calibration and ablation
This page holds the tables behind the report. The full system fills 50 trades and wins 34.0%; removing evidence leaves 25 fills and 28.0%; removing the Critic lifts fills to 83 with -12.6%. Then the calibration bins, the hidden-name test, coverage 73.8% and quote accuracy 100%.

## D6 — Data status
Data status is the audit page: the ingest tracker counts every download task per source, and the lake tables show rows and coverage, including 74,876 announcements and 5,625 results filings. LLM usage sits at the bottom against the budget, so a reviewer can trace any number in the report.

## R1 — Baselines and agents
Every active strategy lost money on the 16-month test window. The agents finish at -15.7%; buy-and-hold returns +2.5% with a Sharpe of 0.22, and ARIMA is the best price model at -2.5%. The Sharpe gap to buy-and-hold is -1.71, with an interval of -3.33 to -0.20.

## R2 — v2 rules, v3 search, costs
We fixed the rules once and scored them once. Version two lifts the agents' win rate from 40.4% to 45.6%, but profit factor stays below 1.0. Costs decide the sign: price-only v2 goes from +3.8% to -8.6%, with break-even at 31% of costs. In the v3 search, 96 rules, none did both.

## R3 — Ablations and the Critic
The ablation is our most useful table. Removing evidence destroys quality: 28.0% win rate, profit factor 0.23. Removing the Critic nearly doubles the loss: 83 fills instead of 50, -12.6% instead of -5.5%. But accepted and rejected plans differ by -0.12 points, so the Critic is a risk layer, not alpha.

## R4 — Calibration, leakage, explanations
Calibration improves the Brier score from 0.2634 to 0.2495, and mean confidence from 0.551 to 0.492. The hidden-name test masks names and dates: direction agreement 77.5%, masked accuracy 48.1% against 43.4%, so masking did not help. Quote accuracy is 100%, coverage 73.8%.

## H1 — How to run
Running it takes six commands: build the views, prepare prices, features and labels, train the price models walk-forward, generate agent plans over a window, backtest that run, and start the dashboard. Cached runs replay at no cost.

## C1 — Conclusions
The honest headline is negative. After Indian costs the agents do not beat buy-and-hold: -15.7% against +2.5%, a Sharpe gap of -1.71 with an interval from -3.33 to -0.20. Rules move the win rate, not the sign. Evidence helps quality, the Critic helps risk. Limits include survivorship bias and a 16-month window.

## C2 — Closing
The code, the data and every table are in the repository, at github dot com slash RudreshNarwal slash agentic-swing-trade-nse. Thank you.
