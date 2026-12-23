# Rebuild the preprint

Use a fresh copy of this directory with Python 3.11 or later, curl and Tectonic on PATH. The published builds used Tectonic 0.17.0 and the Python packages in [requirements-pdf.txt](requirements-pdf.txt). These packages support the PDF checker. Model experiments have separate requirements in [REPRODUCE.md](REPRODUCE.md).

The [LaTeX source](paper.tex) uses the official [JMLR style at revision f413f638](https://github.com/JmlrOrg/jmlr-style-file/blob/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty) with the preprint option. This independent manuscript makes no claim of submission, acceptance or endorsement. Obtain the style separately and preserve the file and its notices unchanged, with LF line endings. The build checks SHA-256 `a430a875d561235951800e4e21d2631e18ddf0b369646ec276f43ea5080f27c3`.

~~~sh
python -m pip install -r requirements-pdf.txt
curl -fL https://raw.githubusercontent.com/JmlrOrg/jmlr-style-file/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty -o jmlr2e.sty
python -B build.py --output rebuilt.pdf
python -B check_pdf.py rebuilt.pdf
~~~

On Windows use PowerShell 7 and curl.exe. The build uses a temporary directory. For an offline repeat use the same style and add --cached to the build command after Tectonic has populated its cache. Without an output option the build replaces paper.pdf on success. Keep the published files intact when testing the [manifest](SHA256SUMS).

The default SOURCE_DATE_EPOCH is the timestamp of the underlying v1.2 commit. Compare the printed SHA-256 with the manifest in a matching environment. Different TeX installations can change the PDF bytes. The JMLR proof environment ends with a forced line break. Underfull box notices there are expected. Check any other warnings and inspect the pages visually. The checker tests common layout and metadata issues. It cannot certify content or mathematical correctness.

The [MIT notice](STYLE-LICENSE) covers the build and PDF check helpers and the underlying blank starter. The official style, TeX software and embedded font subsets retain their upstream terms. See [README.md](README.md) for the separate licenses on research materials.

## Reproduce the figure

The build reads [uniform.tex](uniform.tex), a vector rendering of [uniform.svg](uniform.svg). The SVG comes from [plot.py](plot.py) and [the Gaussian fit records](results/gaussian.csv). The diagram uses the original curves, colors, point coordinates and labels with LaTeX lettering. In a disposable copy use UTF-8 output and run

~~~sh
python -B plot.py > uniform.svg
python -B figure.py > uniform.tex
~~~

The [verifier](verify.py) regenerates and compares both representations in memory.
