.PHONY: test demo

PYTHON ?= python3

test:
	PYTHONPATH=. $(PYTHON) -m pytest -q

demo:
	PYTHONPATH=. $(PYTHON) scripts/cluster_embeddings.py examples/segment_embeddings.json --output /tmp/transverse_clustered.json
	PYTHONPATH=. $(PYTHON) scripts/assign_roles.py /tmp/transverse_clustered.json
