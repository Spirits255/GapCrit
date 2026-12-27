# Contributing

Describe the affected method, dataset, and paper table in each proposed change. A minimal example is especially helpful for issues involving parsing, sampling or scoring.

Run these checks from the repository root with the [CPU dependencies](requirements.txt) installed.

```bash
python3 -B -m unittest discover -s tests
python3 -B tests/check_index.py
python3 -B reproduce.py --check
```

Keep new run outputs in a separate working directory. Preserve the released reference observations when changing analysis code. Explain any intended change to a reported number and identify the evidence behind it. Keep credentials, third-party text archives, model checkpoints and private paths out of commits and issue reports.
