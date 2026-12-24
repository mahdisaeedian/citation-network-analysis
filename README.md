# Citation keyword network analysis

**Author:** [Mahdi Saeedian](https://github.com/mahdisaeedian)

A bibliometric tool for mapping a research field from Web of Science exports. It reads the records, extracts and cleans author and indexed keywords, builds a keyword co-occurrence network, finds clusters, and draws static and interactive network maps along with keyword trends over time.

## What is in this repository

| Script | What it does | Reads | Writes |
|---|---|---|---|
| `citation_network.py` | Reads Web of Science plain-text exports, extracts keywords, builds a keyword co-occurrence network, clusters it, and draws static and interactive network maps and trend charts. | see script | `output/keyword_network_platformcite.png`, `output/keyword_network_interactive.html`, `output/keyword_frequency_platformcite.png` |

`data/` is where you put input files and `output/` is where results go. Neither folder's contents are uploaded to GitHub.

## Requirements

- Python 3.10 or newer
- Install the packages: `pip install -r requirements.txt`

## Input data and where to get it

Export records from Web of Science as **plain text** (full record, 500 per file) and save them in `data/` with names like `download 1-500.txt`, `download 501-1000.txt`. `samples/input_download 1-500.txt` shows the record format (fields such as TI, DE, ID, PY, TC).

## How to run

```bash
python citation_network.py
```
Outputs go to `output/`, including `keyword_network_interactive.html` (open it in a browser) and PNG figures.

## Sample input and output

The `samples/` folder shows what the files look like:

- `samples/input_download 1-500.txt`: one Web of Science record in the export format (illustrative)
- `samples/output_keyword_frequencies_example.csv`: keyword frequencies (illustrative)

## Licence

MIT. See `LICENSE`.
