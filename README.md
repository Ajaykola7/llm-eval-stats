# llm-eval-stats

Statistics for model evals, in plain Python with no dependencies. It answers the questions a leaderboard number cannot: how sure is this pass rate, is model B really better than model A, and how many test items would it take to know.

```bash
python3 -m evalstats compare model_b.jsonl model_a.jsonl
```

```
model_b vs model_a on 200 items (metric: correct)

  model_b      66.0%   95% interval  59.2% to  72.2%
  model_a      59.5%   95% interval  52.6% to  66.1%
  difference   +6.5 points   95% interval -1.0 to +13.5 (paired bootstrap)

  passed by both: 98   only model_b: 34   only model_a: 21   neither: 47
  McNemar exact test: p = 0.1048

Verdict: no clear difference. These results cannot tell the two apart.
A gap of 6.5 points with this much disagreement needs about 509 items to detect reliably.
```

## Five ways an eval number misleads

Each of these is reproduced by a file in `examples/`.

### 1. A gap of a few points on a few hundred items is usually noise

The two files above are simulated (`examples/make_synthetic.py`). In the simulation model B is truly better: on every task its chance of passing is 5 points higher. 200 tasks still cannot show it. Repeating the simulation 1,000 times with fresh tasks (`examples/power_simulation.py`):

- the test found B better in 193 runs (19%)
- B scored level with or below A in 102 runs (10%)

So a 200-task eval misses a real 5-point improvement four times out of five, and one time in ten it points the wrong way. With the two models disagreeing on about 27% of tasks, as here, it takes about 860 tasks to detect a 5-point gap reliably.

### 2. A big gap on a handful of items can be real

These are the actual results of the two baseline agents in my [robot-agent-evals](https://github.com/Ajaykola7/robot-agent-evals) repo, 12 scenarios each:

```bash
python3 -m evalstats compare examples/robot-agent-evals/bfs-planner.json \
    examples/robot-agent-evals/naive-straight-line.json --key scenario --metric solved
```

```
bfs-planner vs naive-straight-line on 12 items (metric: solved)

  bfs-planner          100.0%   95% interval  75.8% to 100.0%
  naive-straight-line   25.0%   95% interval   8.9% to  53.2%
  difference           +75.0 points   95% interval +50.0 to +100.0 (paired bootstrap)

  passed by both: 3   only bfs-planner: 9   only naive-straight-line: 0   neither: 0
  McNemar exact test: p = 0.0039

Verdict: bfs-planner scores higher, and the gap is unlikely to be chance.
```

Nine disagreements, all in the same direction, is a 1-in-256 event if the two were equally good. Sample size matters only in relation to the size of the gap.

### 3. A perfect score is not 100%

12 out of 12 above is reported as "75.8% to 100%", not "100%". The textbook interval, p ± 1.96·√(p(1−p)/n), has zero width at a perfect score and claims certainty. With 20 items and a true rate of 5% it contains the truth only 64% of the time while claiming 95% (worked out exactly in the tests, not simulated). The Wilson interval used here stays between 92% and 98% at that size for every true rate from 2% to 98%.

```bash
python3 -m evalstats interval 0 30
```

```
0 of 30 passed: 0.0%

  Wilson (use this)          0.0% to  11.4%
  Clopper-Pearson (exact)    0.0% to  11.6%
  Wald (textbook)            0.0% to   0.0%
```

Zero failures in 30 runs is consistent with a failure rate of up to 11%.

### 4. Five trials of one task are not five independent results

`examples/repeated_trials.jsonl` has 50 tasks with 4 trials each (simulated). A model either tends to get a task or tends not to, so trials of one task move together.

```python
from evalstats import clustered_mean, load_records

rows = load_records("examples/repeated_trials.jsonl")
result = clustered_mean([float(r["correct"]) for r in rows], [r["id"] for r in rows])
print("%.3f  naive SE %.3f  clustered SE %.3f  worth %.0f independent scores" % (
    result.mean, result.naive_standard_error, result.standard_error, result.effective_n))
# 0.640  naive SE 0.034  clustered SE 0.052  worth 85 independent scores
```

Counting the 200 scores as independent gives an interval of 57.1% to 70.3%. Allowing for the grouping gives 53.8% to 74.2%. In the tests, a simulation of this situation shows the naive 95% interval containing the truth less than 75% of the time.

### 5. A judge can agree 90% of the time and be worthless

```python
from evalstats import agreement_rate, cohens_kappa

person = [True] * 90 + [False] * 10      # 90% of answers really are correct
judge = [True] * 100                     # a judge that approves everything
print(agreement_rate(judge, person), cohens_kappa(judge, person))
# 0.9 0.0
```

Cohen's kappa measures agreement beyond what the label frequencies alone would produce.

## What is in the library

| Function | Use |
|---|---|
| `wilson_interval`, `clopper_pearson_interval` | Interval for a pass rate |
| `bootstrap_ci` | Interval for any statistic of independent scores |
| `paired_bootstrap` | Interval for the difference between two systems on the same items |
| `mcnemar_exact` | Exact test for paired pass/fail results |
| `sign_flip_test` | Paired permutation test for any numeric score |
| `clustered_mean`, `cluster_bootstrap_ci` | Mean and interval when scores come in related groups |
| `cohens_kappa`, `agreement_rate` | Judge against human labels |
| `sample_size_two_proportions`, `sample_size_paired` | Items needed to detect a gap |
| `minimum_detectable_difference`, `sample_size_for_margin` | What a given eval size can show |
| `compare`, `format_report` | The full comparison shown at the top |

Planning an eval:

```bash
python3 -m evalstats sample-size 0.70 0.75
# Different items for each system: 1251 items per system
python3 -m evalstats sample-size 0.70 0.75 --paired --discordant 0.15
# Same items for both systems, disagreeing on 15% of them: 469 items
```

Running both models on the same items needs far fewer items, because most items are passed or failed by both and only the disagreements carry information.

### Input files

A JSON array or JSON Lines, one record per item. `--key` names the field that identifies the item (default `id`) and `--metric` the field with the score (default `correct`), which may be true/false or a number. An item that appears more than once is treated as repeated trials and averaged, so each item counts once.

## Quick start

Python 3.9 or later. Nothing to install.

```bash
python3 -m unittest discover -s tests -t .    # 96 tests, about 4 seconds
python3 -m evalstats --help
```

## How it was checked

- **Against SciPy and scikit-learn**: Wilson and Clopper-Pearson intervals, the McNemar test and Cohen's kappa are compared with the reference libraries on hundreds of random inputs. Those tests are skipped if the libraries are not installed; the library itself never imports them.
- **Exact coverage**: for a pass/fail outcome the chance that an interval contains the truth can be summed over every possible result. The tests do that for every true rate from 2% to 98% and check that Clopper-Pearson never drops below 95% and Wilson averages 95%.
- **Two routes to one answer**: for pass/fail scores the permutation test must equal the McNemar test, and it does to 12 decimal places. With one score per group, the clustered standard error must equal the ordinary one.
- **Sample-size formulas** are checked by simulation: generate data at the computed size, run the test, and confirm the detection rate is close to the 80% asked for.
- **Hand calculations** for each formula.
- The tests found one real bug during development: the McNemar test overflowed at around 1,000 disagreements. Nine further bugs planted on purpose were each caught.

## Limits

- The percentile bootstrap is too narrow with fewer than about 20 items. For pass/fail results the report uses the Wilson interval and the exact McNemar test instead, which hold at any size.
- `clustered_mean` uses a normal approximation, which is too narrow with fewer than about 30 groups. `cluster_bootstrap_ci` is the alternative.
- One comparison at a time. Comparing many models or many metrics needs a correction for multiple comparisons, which is not included.
- The sample-size formulas are the standard normal approximations.
- `model_a.jsonl`, `model_b.jsonl` and `repeated_trials.jsonl` are simulated. Only the `robot-agent-evals` files are real results.

## Background

The approach follows Evan Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations" (2024), which argues for standard errors, clustering, paired comparisons and power analysis in model evaluation.

## How it was built

Built with [Claude Code](https://claude.com/claude-code), an AI coding agent, as a pair programmer. Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
