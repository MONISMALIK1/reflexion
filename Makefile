.PHONY: help test install clean run bench download

help:		## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

test:		## Run the offline test suite (no API key needed)
	cd .. && python -m unittest discover -s reflexion/tests -t . -v

install:	## Editable install of the package
	pip install -e .

run:		## Solve a question: make run ARGS='"Who wrote Hamlet?" --gold "William Shakespeare"'
	python -m reflexion $(ARGS)

bench:		## Benchmark on HotpotQA: make bench N=20 T=3
	python -m reflexion --bench --num $(or $(N),20) --trials $(or $(T),3)

download:	## Cache the HotpotQA dev split locally
	python -m reflexion --download

clean:		## Remove caches and build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	rm -rf *.egg-info build dist .eggs
