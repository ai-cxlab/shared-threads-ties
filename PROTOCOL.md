# Analysis protocol (written before any tie outcome was tabulated; Rust = development, Lean and BCA = confirmation)
Tie: first explicit @-mention (non-silent) or quote-reply between two human accounts, either direction.
Risk set: dyads co-active in the same stream-week with no tie up to the end of that week.
Exposure: posted in >=1 common topic in that stream-week. Comparison: co-active in the stream-week, no common topic.
Outcome: first tie in the next 4 weeks, located in a topic the dyad did not share in the exposure week.
E1 crude RR. E2 Mantel-Haenszel RR within stream-week x activity bins. E3 fixed-margin (user x topic) permutation ratio.
E4 same-topic contrast: overlapping vs temporally separated co-participation (topic interest held fixed).
E5 direction: does the later arriver initiate the first tie more than the earlier one?
H1 E2>1 and E3>1. H2 effect falls with thread size. H3 E4>1. H4 E5>0.5. H5 estimates attenuate from E1 to E3.
CIs: pigeonhole (user-clustered) bootstrap.

## Additions and deviations (made after seeing Rust E1-E4 and Lean E1-E4)
- E4: the strata were coarsened and ">7 d" replaced ">30 d" as the reference, because fine strata left few comparable pairs.
- Added after the results: in-topic ties treated as (a) non-events, (b) exclusions, (c) events; specification grid; simulation; prediction. These are exploratory.
