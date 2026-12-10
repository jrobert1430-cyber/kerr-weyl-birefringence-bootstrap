.PHONY: all verify-lean verify-py paper clean

LEAN ?= $(shell command -v lean 2>/dev/null || echo $(HOME)/.elan/bin/lean)
UV ?= uv
PDFLATEX ?= pdflatex
BIBTEX ?= bibtex

all: verify-lean verify-py paper

verify-lean:
	$(LEAN) M9_Kerr_W3_W4_Bootstrap.lean

verify-py:
	$(UV) run --with numpy --with sympy python3 verify/m9_kerr_exact_entropy_and_weyl.py
	$(UV) run --with numpy --with sympy python3 verify/verify_m9_eikonal_sign_and_species.py
	$(UV) run --with numpy --with scipy --with sympy --with mpmath python3 verify/m9_kerr_master_verification.py

paper:
	cd paper && $(PDFLATEX) -interaction=nonstopmode main.tex \
	  && $(BIBTEX) main \
	  && $(PDFLATEX) -interaction=nonstopmode main.tex \
	  && $(PDFLATEX) -interaction=nonstopmode main.tex

clean:
	rm -f paper/*.aux paper/*.log paper/*.bbl paper/*.blg paper/*.out \
	      paper/*.toc paper/*.fls paper/*.fdb_latexmk paper/*.synctex.gz
