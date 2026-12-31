# Release helper. Commit your changes, then publish a new version with:
#   make publish         (or: make publish PART=minor / PART=major)
# It bumps the version, commits, pushes and releases. If the version was already raised,
# for example by the pull request workflow, use make release instead.

PACKAGE := simopt-hpo
VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
TAG     := v$(VERSION)
PART    ?= patch

.DEFAULT_GOAL := help
.PHONY: help check build bump ready preflight github-release release publish
.NOTPARALLEL:

help:
	@echo "$(PACKAGE) $(VERSION)"
	@echo "  make check                 lint and test"
	@echo "  make build                 build the wheel and sdist into dist/"
	@echo "  make bump [PART=patch]     only raise the version (patch, minor or major)"
	@echo "  make publish [PART=patch]  bump, commit, push and publish the new version to PyPI"
	@echo "  make release               publish the current version ($(VERSION)) without bumping"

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
	echo "Version is now $$new"

# The repository is in a state that can be released.
ready:
	@fail() { echo "Cannot release: $$1" >&2; exit 1; }; \
	command -v gh >/dev/null || fail "GitHub CLI missing (https://cli.github.com, then gh auth login)"; \
	gh auth status >/dev/null 2>&1 || fail "not logged in to GitHub (gh auth login)"; \
	test "$$(git branch --show-current)" = main || fail "not on the main branch"; \
	test -z "$$(git status --porcelain)" || fail "uncommitted changes (commit them first)"; \
	git fetch -q origin main || fail "could not reach GitHub"; \
	test "$$(git rev-parse HEAD)" = "$$(git rev-parse origin/main)" || fail "main differs from GitHub (push or pull first)"

# The current version has not been released yet.
preflight: ready
	@fail() { echo "Cannot release $(VERSION): $$1" >&2; exit 1; }; \
	grep -qx "version: $(VERSION)" CITATION.cff || fail "CITATION.cff has a different version"; \
	tags=$$(git ls-remote origin "refs/tags/$(TAG)") || fail "could not reach GitHub"; \
	test -z "$$tags" || fail "tag $(TAG) already exists (use make publish for a new version)"; \
	code=$$(curl -s -o /dev/null -w '%{http_code}' https://pypi.org/pypi/$(PACKAGE)/$(VERSION)/json); \
	case $$code in \
	  404) ;; \
	  200) fail "already on PyPI (use make publish for a new version)" ;; \
	  *) fail "could not check PyPI (HTTP $$code)" ;; \
	esac

# Creating the GitHub release starts .github/workflows/publish.yml, which uploads to PyPI.
github-release: preflight
	gh release create $(TAG) --target "$$(git rev-parse HEAD)" --title "$(PACKAGE) $(VERSION)" --generate-notes
	@echo "Upload started: https://github.com/MeMashayekhi/simopt-hpo/actions"

release: preflight check
	@printf 'Publish $(PACKAGE) $(VERSION) to PyPI? This cannot be undone. [y/N] '; \
	read answer; test "$$answer" = y || { echo "Cancelled."; exit 1; }
	@$(MAKE) --no-print-directory github-release

# Nothing is changed until the checks pass and the question is answered. The sub-makes
# after the bump read the new version from pyproject.toml.
publish: ready check
	@code=$$(curl -s -o /dev/null -w '%{http_code}' https://pypi.org/pypi/$(PACKAGE)/$(VERSION)/json); \
	case $$code in \
	  200) ;; \
	  404) echo "$(VERSION) is not on PyPI yet: use make release to publish it without bumping." >&2; exit 1 ;; \
	  *) echo "Could not check PyPI (HTTP $$code)." >&2; exit 1 ;; \
	esac
	@new=$$(uv version --bump $(PART) --dry-run --short) || exit 1; \
	printf "Bump $(VERSION) to $$new, push it to main and publish it to PyPI? This cannot be undone. [y/N] "; \
	read answer; test "$$answer" = y || { echo "Cancelled, nothing changed."; exit 1; }
	@$(MAKE) --no-print-directory bump PART=$(PART)
	git commit -m "Bump version to $$(uv version --short)" pyproject.toml uv.lock CITATION.cff
	git push origin main
	@$(MAKE) --no-print-directory github-release
