# BS-HCT: detecting word-usage change between time periods

Code for the graduation project *Identifying Language Trends in Massive Text
Corpus*. The repository implements **bootstrap-stabilised higher-criticism
thresholding (BS-HCT)** for an unpaired comparison of two time periods, and
applies it to English fiction, historical American newspapers and the Chinese
newspaper *People's Daily*.

Given two periods of a corpus, the pipeline returns the words whose usage
differs between them, together with a data-driven stopping point and an
empirical bound on the false-discovery proportion. It also reports how much
statistical power the corpus can support, which depends on the number of
independent documents and on the amount of text per document.

## Method

For each pair of periods the pipeline runs the following steps.

1. **Per-word p-values.** Each word gets a p-value from the binomial-allocation
   test, as in the higher-criticism approach to word-frequency tables
   (Kipnis, 2022).
2. **Initial selection.** Higher-criticism thresholding (Donoho and Jin, 2008)
   picks the words whose p-values are too small to be noise.
3. **Bootstrap survival.** The selection is repeated on `B` bootstrap
   resamples of the documents. $\hat{N}(n)$ counts the words selected in the
   initial run and in all of the first $n$ resamples. Resampling can be done per
   document or per source cluster (for example one cluster per newspaper title
   or per novel).
4. **Within-period null.** The default splits each period into two halves and
   runs the same procedure on the two halves. The alternative `resample` null
   draws two same-sized with-replacement samples from each period instead, so it
   does not halve the number of independent units. Either construction uses two
   null instances (one per period); $\hat{N}_0(n)$ is the larger of the two null
   counts at step $n$. Any word that survives a null comparison is a false
   discovery by construction.
5. **Stopping rule.** The false-discovery proportion is estimated as
   $\mathrm{FDP}^{+}(n) = (1 + \hat{N}_0(n)) / \max\{\hat{N}(n), 1\}$.
   Rule A stops at the smallest $n$ with $\hat{N}_0(n) = 0$. If rule A is
   never met, rule B stops at the smallest $n$ with
   $\mathrm{FDP}^{+}(n) \le q$ (default `q = 0.1`).

The same code runs on every corpus. Only the loading and tokenisation layer
changes: whitespace tokenisation for English, `jieba` segmentation for Chinese.

## Installation

Python 3.11 is the tested version.

```bash
git clone <this repository>
cd <repository>
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

The download and extraction scripts for the American newspaper corpus also
need `curl` on the `PATH`.

## Data

No corpus text is included in this repository. Each source has its own terms,
and you are responsible for meeting them.

| Track | Source | How to obtain it | Stored as |
|---|---|---|---|
| Chinese | *People's Daily*, 1946-2025, from the Hugging Face dataset `Papersnake/people_daily_news` | `python download_rmrb.py --years 1970-2025` | `raw/data-zh/rmrb/<year>.jsonl.gz` |
| American newspapers | [American Stories](https://huggingface.co/datasets/dell-research-harvard/AmericanStories), an article-level reconstruction of Chronicling America (CC BY 4.0) | `python extract_ca_articles.py --years 1880-1883 1890-1893 --per-year 4000` | `raw/data-en-ca/ca_<year>.jsonl` |
| English COHA sample | COHA, which requires a licence from [English-Corpora.org](https://www.english-corpora.org/) | Supplied by the user | `raw/data/<genre>_<year>_<id>.txt` |

Notes on the data.

- **People's Daily.** The Hugging Face dataset labels the files CC0, but this
  is the uploader's declaration and not a release by the newspaper. Check that
  your use complies with the rights holder's terms before you download.
- **American Stories.** The extraction script streams each yearly archive and
  keeps a random sample of up to `--per-year` articles, so the multi-GB
  archives are never stored. Cite Dell et al. (2023) if you use the data.
  `download_ca_full.py` downloads complete yearly archives instead.
- **COHA.** File names must follow `<genre>_<year>_<id>.txt`. The genre code
  is the leading lowercase string; the scripts use `fic`, `news`, `mag` and
  `nf`.

The People's Daily files for 1970-2025 take about 1.7 GB.

### Where data and results are stored

Data goes under `raw/` and results under `reports/`, both in a *project root*.
The project root is chosen as follows.

1. `BSHCT_PROJECT_ROOT`, if the environment variable is set.
2. Otherwise the parent directory of the repository, if it already contains a
   `raw/` folder.
3. Otherwise the repository itself, which is the usual case for a standalone
   clone.

## Quick start

This example downloads two years of *People's Daily* and compares the 1980s
with the 1990s on a small sample. It needs about 50 MB of data.

```bash
python download_rmrb.py --years 1980 1990
python run_zh_decades.py --pairs 0 --max-per-year 200 --B 30 --no-plot
```

The result is written to
`reports/experiments-zh/rmrb_1980s_vs_1990s_B30.json`. A console line of the
form `N_hat=... N0_hat=... n_stop=...` reports the number of surviving words,
the null baseline and the stopping point. On a sample this small the stopping
rule is not met and the output says so (`rule: not met`), which is the
expected result when the number of documents is small.

If huggingface.co is not reachable from your network, point the download
scripts at a mirror with the standard `HF_ENDPOINT` variable:

```bash
HF_ENDPOINT=https://hf-mirror.com python download_rmrb.py --years 1980 1990
```

`download_rmrb.py` also accepts `--endpoint <url>`.

## Experiment registry

`python main.py list` prints the registered experiments and
`python main.py run <track>` runs them. The `fic` and `news` tracks need the
COHA sample, `ca` needs the extracted American Stories years and `zh` needs
the People's Daily files.

| Track | Runs | Comparison | Purpose |
|---|---|---|---|
| `fic` | `fic-doc`, `fic-cluster` | COHA fiction, 1880s vs 1890s | Main English track, with document-level and source-level resampling |
| `news` | `news-doc` | COHA news, 1880s vs 1890s | Control with many documents but little text |
| `ca` | `ca-doc`, `ca-clean`, `ca-cluster` | American newspapers, 1880-83 vs 1890-93 | Second genre, with and without OCR-fragment filtering, and clustered by newspaper title |
| `zh` | `zh-decades`, `zh-window` | People's Daily, 1970s vs 1980s and 1978-79 vs 1980-81 | Chinese track |

```bash
python main.py run fic                  # one track
python main.py run news ca zh           # several tracks
python main.py run all                  # everything
python main.py run fic --B 500 --seed 3 # override the bootstrap size and seed
python main.py run fic --null-type resample # use the non-halving resample null
```

Every entry point accepts `--no-plot` to write JSON only and `--show` to also
open the figure.

## Scripts

| File | Role |
|---|---|
| `bshct/` | The library: loading, tokenisation, count matrices, HC thresholding, bootstrap, null, stopping rules, reports |
| `main.py` | Unified entry point and experiment registry |
| `run_experiment.py`, `run_experiment_ca.py`, `run_experiment_zh.py` | Older single-experiment command lines for the three tracks |
| `run_all_decades.py` | Runs every adjacent period pair in the COHA sample, with 10-year or 5-year windows |
| `run_zh_decades.py` | Runs the adjacent People's Daily decade pairs from the 1980s onward |
| `replot_from_json.py` | Replots a saved run without rerunning it, keeping figures tied to logged results |
| `woty_example.py` | Builds a direction-labelled newly-emerging-word example from two adjacent runs |
| `download_rmrb.py` | Downloads People's Daily files, with resume and a gzip integrity check |
| `extract_ca_articles.py` | Samples articles from the American Stories yearly archives |
| `download_ca_tarballs.py`, `download_ca_full.py`, `download_ca_prefix.py` | Alternative downloaders for the American Stories archives |
| `summarize_results.py` | Collects every result on disk into one Markdown and CSV table |
| `summarize_scans.py` | Summarises a whole-sample scan into a Markdown report |
| `export_adequacy_table.py` | Builds the corpus-adequacy table used in the thesis |

## Output

Each run writes `<tag>.json` and, unless `--no-plot` is set, `<tag>.png`. The
tag is `<genre>_<period1>_vs_<period2>_B<B>`, with the suffixes `_noproper`,
`_cluster`, `_resample` and any custom suffix appended when they apply.

The JSON file contains these fields.

| Field | Meaning |
|---|---|
| `initial` | Result of the single full-data HC run: number of selected words, HC statistic and threshold |
| `curve` | $\hat{N}(n)$ for $n = 1 \ldots B$ |
| `stable_words` | Words that survived all `B` resamples |
| `top_by_pvalue` | Surviving words ordered by p-value |
| `null.n0_curve` | $\hat{N}_0(n)$, the within-period null |
| `null.fdp_plus` | $\mathrm{FDP}^{+}(n)$ |
| `null.n_stop`, `null.rule` | Stopping point and the rule that produced it |
| `null.words_at_stop` | Words selected at the stopping point |
| `null.records_at_stop` | For each stopping-point word: full-data p-value, counts in both periods, `more_frequent_in`, and a smoothed log2 frequency ratio |
| `null.construction` | `split` or `resample` |

The figure shows $\hat{N}(n)$, $\hat{N}_0(n)$ and $\mathrm{FDP}^{+}(n)$, with
the stopping point marked.

## Reproducing the thesis results

All commands use the default of `B = 300` unless stated otherwise.

| Thesis result | Commands |
|---|---|
| Selection power across corpora | `python main.py run fic news ca zh` |
| People's Daily decade pairs from the 1980s onward | `python run_zh_decades.py` |
| Split-versus-resample null comparison | `python main.py run all --null-type resample --no-plot` |
| Direction-labelled 1990s newly-emerging-word example | `python woty_example.py --previous <1970s/1980s resample JSON> --latest <1980s/1990s resample JSON>` |
| Scan of every adjacent decade pair in the COHA sample | `python run_all_decades.py` |
| Scan of every adjacent five-year pair | `python run_all_decades.py --window 5` |
| Markdown summaries of the two scans | `python summarize_scans.py` and `python summarize_scans.py --window 5` |
| Combined results table and corpus-adequacy table | `python summarize_results.py` and `python export_adequacy_table.py` |

The scans and the full decade pairs take hours. Add `--no-plot` to skip the
figures.

## What the experiments show

- **Power depends on two quantities.** Detection needs many independent
  resampling units and a substantial amount of text in each. A news sample
  with 22 documents and 13k tokens selects no word, and four novels per decade
  cannot support an analysis at the level of novels.
- **Large corpora give large, stable selected sets.** At the stopping point the
  method keeps 295 words in COHA fiction chunks and 668 in the OCR-filtered
  American newspaper sample. The Chinese counts and the corresponding
  false-discovery estimates are recorded in the result files and thesis tables.
- **Digitised text needs a format audit.** On the newspaper sample the
  unfiltered stopping-point list contained 56 two-character OCR fragments out
  of 752 words. After fragment filtering this fell to 7 of 668, and the
  selected words matched documented events.

## Limitations

- The default split null halves the number of independent units on each side.
  The `--null-type resample` alternative avoids that halving; stopping points
  can differ between the two constructions.
- The stopping rule and the selected set depend on the random seed. Report
  several seeds before treating a single count as final.
- Chinese text is segmented with a `jieba` dictionary trained on present-day
  language, and dateline boilerplate is not removed.
- Stopwords are not removed, so function words and numerals can appear in the
  selected sets.

## Citation

If you use this code, please cite the accompanying thesis and link this
repository.

> *Identifying Language Trends in Massive Text Corpus*. MLDS graduation
> project, 2026.

The method builds on the following papers.

- Donoho, D. and Jin, J. (2008). Higher criticism thresholding: optimal
  feature selection when useful features are rare and weak. *Annals of
  Statistics*.
- Kipnis, A. (2022). Higher criticism for discriminating word-frequency tables
  and authorship attribution.
- Blumner, O. and Kipnis group (2026). Robust discriminating word selection
  using bootstrap higher criticism.
- Dell, M. et al. (2023). American Stories: a large-scale structured text
  dataset of historical U.S. newspapers. *NeurIPS 2023 Datasets and
  Benchmarks*.

## License

The code is released under the MIT License; see `LICENSE`. The license does
not cover the corpora, which remain subject to their providers' terms.
