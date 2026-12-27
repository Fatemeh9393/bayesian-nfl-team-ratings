# Data setup

Place an authorized copy of the supplied course schedule file here as `schedule_2024_scores.csv`. The model was executed on the user's 284-row file. The original raw course CSV and preseason win-total file are deliberately not redistributed.

Expected columns:

```text
Date,time,Away,Home,GA,GH,week
```

Rows 1–18 by the week field are the regular season; rows with a later week label are excluded. Blank date labels are forward-filled, and three January 5 records with week=17 are reclassified as week 18 using the dates in the supplied file. The code requires the corrected regular season to contain 272 games and 17 games for each of 32 teams.

The file's observed SHA-256 and data-quality counts are in `../outputs/metrics.json`. If your file differs or validation fails, investigate rather than overriding the checks.
