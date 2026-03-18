CONDA ?= conda
CONDA_ENV ?= plm-clust-manuscript
ENV_FILE ?= environment.yml
RUNNER ?= scripts/run_plm_clust_manuscript.py
CACHE_DIR ?= $(CURDIR)/.cache
MPLCONFIGDIR ?= $(CACHE_DIR)/matplotlib
XDG_CACHE_HOME ?= $(CACHE_DIR)

.PHONY: setup-conda plm-clust-manuscript plm-clust-manuscript-fast

setup-conda:
	@command -v $(CONDA) >/dev/null 2>&1 || (echo "conda was not found in PATH" && exit 1)
	$(CONDA) env update --name $(CONDA_ENV) --file $(ENV_FILE) --prune

plm-clust-manuscript: setup-conda
	mkdir -p "$(MPLCONFIGDIR)" "$(XDG_CACHE_HOME)"
	MPLCONFIGDIR="$(MPLCONFIGDIR)" XDG_CACHE_HOME="$(XDG_CACHE_HOME)" \
	$(CONDA) run --no-capture-output --name $(CONDA_ENV) python $(RUNNER)

plm-clust-manuscript-fast: setup-conda
	mkdir -p "$(MPLCONFIGDIR)" "$(XDG_CACHE_HOME)"
	MPLCONFIGDIR="$(MPLCONFIGDIR)" XDG_CACHE_HOME="$(XDG_CACHE_HOME)" \
	$(CONDA) run --no-capture-output --name $(CONDA_ENV) python $(RUNNER) --skip-long
