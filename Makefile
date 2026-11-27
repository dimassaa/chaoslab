PY := .venv/bin/python

.PHONY: venv test run clean

venv: .venv/bin/python

.venv/bin/python:
	python3 -m venv .venv
	./.venv/bin/python -m pip install --upgrade pip
	./.venv/bin/python -m pip install -r requirements.txt

test: venv
	$(PY) -m pytest

run: venv
	$(PY) -m chaoslab all

clean:
	rm -rf outputs
