# UniVerse-Intel

A 3D universe built from 4 years of university emails (~4.5 GB, ~12K, to be confirmed by parsing), with an ML layer whose results show on the map.

## Selected scope

1. 3D universe UI (dark, immersive, Obsidian-like) with an 8-semester timeline
2. Four ML components behind it (below)

**Included to support these:** parsing and name cleanup, Wrapped recap, Star Profile drawer.
**Not selected yet:** resume/portfolio export, LayoutLMv3 attachment extraction, event and change extraction (suggested).

## Rules

- Stars are courses, societies and offices. No profiles of individual people.
- Raw emails stay local and out of Git. Public demos use synthetic or anonymized data.
- Train on years 1-3, test on year 4.
- An advanced model stays only if it beats the simple one.
- Predictions show confidence and supporting emails.

## ML layer

| Component | Start with | Upgrade to | Shown in UI as | Check |
|---|---|---|---|---|
| Anomaly detection | Rolling z-score | LSTM autoencoder | Supernova flare | Review flagged weeks against the academic calendar |
| Forecasting | Time since last email + Weibull | WTTE-RNN or neural Hawkes | Pulsing ring (next 7 days) | Beat "same week last year"; calibration |
| Cascades | Lagged correlation | Granger test | Flowing particles, "usually follows" | Pattern holds in year 4 |
| Graph | node2vec per semester | TGN | Star positions, dashed tethers | Predicted links appear later |

## Star Profile drawer

Names the sender group has used, typical thread response time, next contact window, unusual weeks, what usually follows, related stars.

## Stack

- Data: Python, mailbox (pypff for .pst), pandas, SQLite
- ML: statsmodels, NetworkX, node2vec; PyTorch and PyTorch Geometric for upgrades
- API: FastAPI
- Frontend: Next.js, TypeScript, Tailwind, react-force-graph-3d, Three.js bloom

## Build order

- [ ] Parse mailbox, deduplicate, group senders
- [ ] Count emails per group per week to see which components have enough signal
- [ ] 3D universe, timeline, Star Profile, Wrapped
- [ ] Anomaly detection
- [ ] Forecasting
- [ ] Cascades
- [ ] Graph
- [ ] Upgrades, only where the data supports them

## Open questions

- Is the export .mbox or .pst?
- How many messages and threads are there really?
