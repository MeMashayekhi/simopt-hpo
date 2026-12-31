# Release helper. Usual sequence for a new version:
#   make bump            (or: make bump PART=minor / PART=major)
#   git commit -am "Bump version" && git push
#   make release

PACKAGE := simopt-hpo
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
TAG     := v$(VERSION)
PART    ?= patch

.DEFAULT_GOAL := help
.PHONY: help check build bump preflight release

help:
	@echo "$(PACKAGE) $(VERSION)"
	@echo "  make check               lint and test"
	@echo "  make build               build the wheel and sdist into dist/"
	@echo "  make bump [PART=patch]   raise the version (patch, minor or major)"
	@echo "  make release             check, then publish $(VERSION) to PyPI via a GitHub release"

check:
	uv lock --check
	uv run ruff check src tests
	uv run pytest -q

build:
	uv build

bump:
	uv version --bump $(PART) --no-sync
	@new=$$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml) && \
	perl -pi -e "s/^version: .*/version: $$new/" CITATION.cff && \
	echo "Now commit and push, then run: make release"

# Everything that would make a release fail or publish the wrong code.
preflight:
	@fail() { echo "Cannot release $(VERSION): $$1" >&2; exit 1; }; \
	command -v gh >/dev/null || fail "GitHub CLI missing (brew install gh, then gh auth login)"; \
	gh auth status >/dev/null 2>&1 || fail "not logged in to GitHub (gh auth login)"; \
	test "$$(git branch --show-current)" = main || fail "not on the main branch"; \
	test -z "$$(git status --porcelain)" || fail "uncommitted changes"; \
	git fetch -q origin main || fail "could not reach GitHub"; \
	test "$$(git rev-parse HEAD)" = "$$(git rev-parse origin/main)" || fail "main differs from GitHub (push or pull first)"; \
	grep -qx "version: $(VERSION)" CITATION.cff || fail "CITATION.cff has a different version"; \
	tags=$$(git ls-remote origin "refs/tags/$(TAG)") || fail "could not reach GitHub"; \
	test -z "$$tags" || fail "tag $(TAG) already exists (run make bump)"; \
	code=$$(curl -s -o /dev/null -w '%{http_code}' https://pypi.org/pypi/$(PACKAGE)/$(VERSION)/json); \
	case $$code in \
	  404) ;; \
	  200) fail "already on PyPI (run make bump)" ;; \
	  *) fail "could not check PyPI (HTTP $$code)" ;; \
	esac

# Creating the GitHub release starts .github/workflows/publish.yml, which uploads to PyPI.
release: preflight check
	@printf 'Publish $(PACKAGE) $(VERSION) to PyPI? This cannot be undone. [y/N] '; \
	read answer; test "$$answer" = y || { echo "Cancelled."; exit 1; }
	gh release create $(TAG) --target "$$(git rev-parse HEAD)" --title "$(PACKAGE) $(VERSION)" --generate-notes
	@echo "Upload started: https://github.com/MeMashayekhi/simopt-hpo/actions"
