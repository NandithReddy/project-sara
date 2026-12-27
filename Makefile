# uv may not be on PATH yet (installer puts it in ~/.local/bin).
UV := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)

.PHONY: install install-train test lint format compile readme sample reproduce audit

install:          ## Create .venv if needed and install pinned deps
	$(UV) venv .venv --python 3.12 --allow-existing
	$(UV) pip install -r requirements.txt

install-train:    ## Add training deps (torch, transformers). Never on the runtime path.
	$(UV) pip install -r requirements-train.txt

test:             ## Run the test suite
	$(UV) run pytest

lint:             ## Check style and formatting (no writes)
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:           ## Apply formatting and safe autofixes
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

readme:           ## Redraw the headline charts from the CSVs, then regenerate README.md
	$(UV) run python -m eval.headline
	$(UV) run python scripts/write_readme.py

# --universal keeps the platform markers from the .in files. Without it uv pins
# for the machine it runs on, and the Apple-only parakeet-mlx stack lands in
# requirements.txt unconditionally -- which made `make install` fail on Linux.
compile:          ## Re-pin both requirement sets; train is constrained by runtime
	$(UV) pip compile --universal --python-version 3.12 requirements.in -o requirements.txt
	$(UV) pip compile --universal --python-version 3.12 requirements-train.in -c requirements.txt -o requirements-train.txt

JFK_WAV    := data/raw/jfk.wav
JFK_URL    := https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav
JFK_SHA256 := 59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e

sample:           ## Fetch the optional jfk.wav sample the two real-speech VAD tests use
	@mkdir -p data/raw
	@test -f $(JFK_WAV) || curl -fsSL -o $(JFK_WAV) $(JFK_URL)
	@echo "$(JFK_SHA256)  $(JFK_WAV)" | shasum -a 256 -c -

reproduce:        ## Regenerate every result from the frozen set, then fail if a number moved
	$(UV) run python scripts/run_baselines.py
	$(UV) run python -m eval.sweep
	$(UV) run python -m eval.conditions
	$(MAKE) readme
	$(UV) run python scripts/check_reproduction.py

audit:            ## Check both pinned requirement sets against known vulnerabilities
	$(UV) tool run pip-audit -r requirements.txt --disable-pip --no-deps
	$(UV) tool run pip-audit -r requirements-train.txt --disable-pip --no-deps
