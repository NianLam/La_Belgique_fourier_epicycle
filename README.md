# Belgium Border Fourier Visualization and Analysis

## HTML Website
+ **Live Project Website:** https://nianlam.github.io/La_Belgique_fourier_epicycle/
+ **Interactive Epicycle Visualisation:** https://nianlam.github.io/La_Belgique_fourier_epicycle/belgium_split_epicycles.html
+ **Overview:** Hosted via GitHub Pages from this repository. `index.html` presents the research question, dataset, analyses, and findings, and links directly to `belgium_split_epicycles.html`, where visitors can adjust the number of Fourier harmonics ($K$) and watch the orthogonal epicycle reconstruction and error calculation.

## Research Question
How many Fourier harmonics ($K$) are needed to reconstruct the geographic border of Belgium with equal-aspect latitude scaling, and how quickly do the strongest harmonic modes capture the border's overall shape?

## Dataset
+ **Primary dataset:** `BEL_10m.geo.json` (included in this repository; click the file and select **Raw** to download).
+ **Preprocessing:** The border polygon is extracted, resampled evenly along its arc length, and scaled in longitude by $\cos(\bar{\phi})$ (cosine of mean latitude) so east–west and north–south proportions remain physically accurate. A built-in fallback coordinate array is also included in the Python script in case the external file is missing. (although it has only 20 points)

## Analyses and Main Findings
1. **Approximation Error Convergence (`fig1_error_convergence.pdf`):**
   + Evaluates the relative reconstruction error as the number of harmonics $K$ increases from $1$ up to $300$ (printed in 100 rows with a step of 3).
   + **Finding:** Error drops steeply at low values of $K$ (falling below 0.3% within the first ~25 harmonics) and drop with a tiny fractions of one percent as more harmonics are added. It shows that a compact set of low-frequency modes captures the somewhat "good-enough" border of Belgium. Similar to the economics effect diminishing marginal return.
2. **Harmonic Amplitude and Cumulative Share (`fig2_harmonic_energy.pdf`):**
   + Ranks Fourier modes from strongest to weakest and tracks cumulative amplitude share across ranks.
   + **Finding:** A small group of first low-frequency modes accounts for the huge part of the border's shape, while higher-order harmonics contribute smaller and smaller refinements for fine local bends. Again, diminishing marginal return.

## Repository Structure
+`README.md` — Project documentation, findings, repository structure, and live website URLs.
+`BEL_10m.geo.json` — Geographic boundary dataset for Belgium. (included directly in this repository), derived from Natural Earth 1:10m Cultural Vectors (Admin 0 – Countries boundary for Belgium).
+`La_Belgique_fourier_python.py` — Main Python script for Fourier decomposition and border reconstruction. (I asked Gemini to write me the python code. It automatically gives me the code that results in visualization with only one epicycle at first. If you want to see 2-epicycle visualization like my html here, remember to ask for a split-epicycle visualization)
+ `Error analysis and extracting pdf visualization.py` — Python analysis script computing error convergence, harmonic rankings, and exporting the PDF figures. (also written by Gemini)
+`fig1_error_convergence.pdf` — Exported PDF chart of reconstruction error vs. number of harmonics ($K$).
+`fig2_harmonic_energy.pdf` — Exported PDF chart of ranked harmonic amplitudes and cumulative share.
+`index.html` — Main HTML project overview website (also by Gemini).
+`belgium_split_epicycles.html` — Interactive split epicycle visualisation with a $K$ slider. This is my favorite part.
