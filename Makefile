PY ?= python
DELAYS ?= 0 25 50 100 150 200
FRACS  ?= 0.1 0.2 0.3 0.5 0.75
SEED   ?= 42

IBM_BACKEND ?= ibm_fez
# same settings as the first hardware runs (2026-12-06): 20 qubits x 100 circuits x 1 shot
IBM_OPTS ?= --qubits 20 --circuits 100 --shots 1 --backend $(IBM_BACKEND) --seed $(SEED)

.PHONY: install test sim-ideal sim-noisy ibm ibm-eve ibm-dd ibm-sparse analyze paper paper-ieee digest all clean

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

sim-ideal:
	$(PY) code/bb84.py --mode ideal --eve-frac 0 1 --seed $(SEED)

sim-noisy:
	$(PY) code/bb84.py --mode fake --delay-us $(DELAYS) --eve-frac 0 1 --seed $(SEED)
	$(PY) code/bb84.py --mode fake --eve-frac $(FRACS) --seed $(SEED)

ibm:          # QBER vs delay, with and without Eve
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --eve-frac 0 1

ibm-dd:       # same delays without and with dynamical decoupling, one session
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --dd none
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --dd xx
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --dd x4

ibm-sparse:   # crosstalk test: dense vs sparse layout, one session
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --layout auto
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --layout sparse
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --delay-us 0 50 100 200 --layout sparse --dd xx

ibm-eve:      # partial interception sweep at tau = 0
	$(PY) code/bb84.py --mode ibm $(IBM_OPTS) --eve-frac $(FRACS)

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
	rm -f paper/figures/*.pdf paper/figures/*.png paper/figures/*.csv
	cd paper && rm -f *.aux *.log *.bbl *.blg *.out main.pdf main_ieee.pdf digest.pdf
