PY ?= python
DELAYS ?= 0 25 50 100 150 200
FRACS  ?= 0.1 0.2 0.3 0.5 0.75

.PHONY: install test sim-ideal sim-noisy ibm analyze paper paper-ieee digest all clean

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

sim-ideal:
	$(PY) code/bb84.py --mode ideal --eve-frac 0 1

sim-noisy:
	$(PY) code/bb84.py --mode fake --delay-us $(DELAYS) --eve-frac 0 1
	$(PY) code/bb84.py --mode fake --eve-frac $(FRACS)

ibm:
	$(PY) code/bb84.py --mode ibm --delay-us 0 50 100 200 --eve-frac 0 1

analyze:
	$(PY) code/analyze.py

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && \
	pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

paper-ieee:   # needs IEEEtran.cls (built into Overleaf and full TeX Live)
	cd paper && pdflatex -interaction=nonstopmode main_ieee.tex && bibtex main_ieee && \
	pdflatex -interaction=nonstopmode main_ieee.tex && pdflatex -interaction=nonstopmode main_ieee.tex

digest:       # 2-page IEEE-Magnetics/TMRC-style digest (self-contained)
	cd paper && pdflatex -interaction=nonstopmode digest.tex && bibtex digest && \
	pdflatex -interaction=nonstopmode digest.tex && pdflatex -interaction=nonstopmode digest.tex

all: sim-ideal sim-noisy analyze paper

clean:
	rm -f data/*.csv paper/figures/*.pdf paper/figures/*.png paper/figures/*.csv
	cd paper && rm -f *.aux *.log *.bbl *.blg *.out main.pdf main_ieee.pdf digest.pdf
