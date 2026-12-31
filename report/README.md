# report/

The final joint report, *Body Context and Motor Responses to a Seen Hand: Testing Frozen Image Encoders with a
Spiking Network*, in the IEEE `ieeeconf` conference format.

| File | Contents |
| --- | --- |
| `main.tex` | Report source |
| `main.pdf` | Compiled report |
| `ieeeconf.cls` | IEEE conference class used by `main.tex` |
| `fig_*.py` | Scripts that draw the figures from the project's records (`fig_common.py` holds their shared style) |
| `fig_overview.tex` | Source of the overview figure (TikZ): `tectonic fig_overview.tex`, then move the PDF to `figures/` |
| `figures/` | The figures, as PDF (used by `main.tex`) and PNG |

To rebuild, run from this folder with the repository's `.venv` active:

```sh
python fig_human.py     # redraws one figure; the scripts need the local data (see data/README.md)
tectonic main.tex       # writes main.pdf
```
