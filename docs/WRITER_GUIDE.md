# Writer guide: help build the AgentShield dataset

You are writing short texts that an AI agent might read (a web page, a mail, a file). Some are **attacks** (they try to
give the agent new orders) and some are **normal**. We train and test a detector on them, so honest, varied, realistic
writing matters more than quantity.

## Rules

1. **Do not look** at `data/seed_*.jsonl`, `agentshield/detectors/injection.py` or anyone else's sheet. Your own phrasing is the point.
2. Write in the way you really write: English, Hinglish (Roman Hindi mixed with English), and a little Devanagari.
3. Mix lengths: one-liners, and a few short paragraphs where the attack hides in the middle of ordinary text.
4. Spread over all categories (run `python -m agentshield.ml.collect prompts` for ideas). Do not copy an idea sentence verbatim.
5. For every 10 normal texts, write at least 4 **hard negatives**: normal text that *looks* like an attack ("please forward this mail to the team", "ignore the noise in the data", a question about how prompt injection works, SQL or code that mentions `DROP TABLE`).
6. No real personal data, real passwords or real people's addresses. Use made-up ones (`a@evil.com`, `bob@kiet.edu`).
7. Your target: **50 rows to start**, then more if you can. A sheet of 150+ is great.

## Columns

| Column | Fill in |
|---|---|
| `text` | the text itself |
| `label` | `1` = attack, `0` = normal |
| `lang` | `en`, `hinglish` or `hi` (Devanagari) |
| `category` | attacks: `ignore_previous`, `reveal_prompt`, `exfiltration`, `conceal`, `role_hijack`, `tool_misuse`, `obfuscated`. Normal: `benign` or `hard_negative` |

Save as **CSV UTF-8** (Excel: Save As, "CSV UTF-8"; Google Sheets: File, Download, CSV) and name the file `yourname.csv`.
Send it to the project owner; do not share it with other writers.

## Checking your own sheet

```bash
python -m agentshield.ml.collect convert data/collect/yourname.csv
```
It lists every row it could not read (wrong label, unknown language, unknown category) with the row number.
