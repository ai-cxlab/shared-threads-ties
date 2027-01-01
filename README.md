# Code for "Shared threads mark ties more than they make them"
`bash run_all.sh` clones the three public archives at fixed commits and rebuilds every number, table value and figure in the paper.

| File | Step |
|---|---|
| extract.py, prep.py | read the archives, remove automated accounts, replace names with numeric codes, extract mentions and quotations |
| core.py | risk set, activity strata, Mantel-Haenszel ratio, pigeonhole bootstrap |
| e1.py, e3.py | raw and stratified ratios, fixed-margin permutation |
| e4.py, e4b.py | same-thread contrast and direction |
| e5.py | specification grid, subgroups, place of the first tie |
| sim.py, pred.py | simulation, prediction |
| build.py | numbers.tex and figures |

`results/` holds the aggregate outputs used in the paper. The intermediate files `raw.pkl` and `*.pkl` contain account names or user-level rows from the archives: do not share them. PROTOCOL.md is the analysis protocol with its later changes.

## Data
The chat archives are public and are not copied here, because they contain account names and messages. `run_all.sh` downloads them from their original repositories:
- https://github.com/leanprover-community/archive (4a4a212b)
- https://github.com/rust-lang/zulip_archive (f9d345fb)
- https://github.com/bytecodealliance/zulip-archive (4b5de2e8)

## Author and licence
Hanjin Lee, Handong Global University, ORCID 0000-0002-4068-1336. Code: MIT licence.
