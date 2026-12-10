# Notebooks

`coursera/` holds the original course submissions. It is git-ignored and kept only locally,
because publishing graded course work breaks the Coursera Honor Code.

| Notebook | Course | Reproduced by |
|---|---|---|
| `HugoFProject_RL.ipynb` | Course 3: IRL market model (GMR / log-OU), Dow 30 and S&P 500 | `configs/coursera_c3_dji.yaml`, `configs/gmr_spx.yaml` |
| `QED_DJI_calibration_Coursera_course_4-2.ipynb` | Course 4: QED model and Kramers default rates | `configs/coursera_c4_qed_dji.yaml` |

They read `dja_cap.csv` from their own folder and expect the original *undated*
layout. To re-run them as they are, copy `data/raw/dja_cap_nodates.csv` next to them
as `dja_cap.csv`. Their generated dates (weekdays from 2010-01-04) ignore exchange
holidays and end on 2017-12-22 instead of 2018-04-09, about 3.5 months early. See the README.

For new analysis, import the package rather than copying notebook code:

```python
from irlmarket.config import Config
from irlmarket.pipeline import run

out = run(Config.from_yaml("../configs/qed_dji.yaml"))
out.fit.param_table(); out.kramers; out.metrics
```
