.PHONY: all install data deid extract model equity figures page test clean llm-eval

PY ?= python
export PYTHONPATH := src

all: data deid extract model equity figures page ## full pipeline, no API key required

install:
	pip install -e ".[dev]"

data:
	$(PY) -m chartsense.data.generate
	$(PY) -m chartsense.data.adversarial

deid:
	$(PY) -m chartsense.evaluate.deid_eval

extract:
	$(PY) -m chartsense.extract.learned --train
	$(PY) -m chartsense.extract.pipeline --provider rules
	$(PY) -m chartsense.extract.pipeline --provider learned
	$(PY) -m chartsense.evaluate.extract_eval

# requires ANTHROPIC_API_KEY and `pip install -e ".[llm]"`
llm-eval:
	$(PY) -m chartsense.extract.pipeline --provider llm --split test --limit 300 --workers 8
	$(PY) -m chartsense.evaluate.extract_eval

model:
	$(PY) -m chartsense.model.train

equity:
	$(PY) -m chartsense.model.equity

figures:
	$(PY) -m chartsense.evaluate.figures

page:
	$(PY) scripts/build_page.py

test:
	$(PY) -m pytest tests -q

clean:
	rm -rf data/raw data/interim reports/*.json reports/figures/*.png reports/*.csv
