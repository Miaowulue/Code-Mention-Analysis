#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$ROOT/ltr" "$ROOT/ablots" "$ROOT/swe"

clone_or_reuse() {
  local url="$1"
  local target="$2"
  local legacy="${3:-}"

  if [ -d "$target/.git" ]; then
    echo "skip $target"
    return
  fi
  if [ -e "$target" ]; then
    echo "target exists but is not a git repository: $target" >&2
    exit 1
  fi
  if [ -n "$legacy" ] && [ -d "$legacy/.git" ]; then
    echo "rename $legacy -> $target"
    mv "$legacy" "$target"
    return
  fi
  git clone "$url" "$target"
}

clone_or_reuse https://github.com/eclipse-aspectj/aspectj.git "$ROOT/ltr/AspectJ" "$ROOT/ltr/aspectj"
clone_or_reuse https://github.com/eclipse/birt.git "$ROOT/ltr/Birt" "$ROOT/ltr/birt"
clone_or_reuse https://github.com/eclipse-platform/eclipse.platform.ui.git "$ROOT/ltr/Eclipse_Platform_UI" "$ROOT/ltr/eclipse.platform.ui"
clone_or_reuse https://github.com/eclipse-jdt/eclipse.jdt.ui.git "$ROOT/ltr/JDT" "$ROOT/ltr/eclipse.jdt.ui"
clone_or_reuse https://github.com/eclipse-platform/eclipse.platform.swt.git "$ROOT/ltr/SWT" "$ROOT/ltr/eclipse.platform.swt"
clone_or_reuse https://github.com/apache/tomcat.git "$ROOT/ltr/Tomcat" "$ROOT/ltr/tomcat"

clone_or_reuse https://github.com/apache/derby.git "$ROOT/ablots/derby"
clone_or_reuse https://github.com/apache/incubator-kie-drools.git "$ROOT/ablots/drools"
clone_or_reuse https://github.com/apache/logging-log4j2.git "$ROOT/ablots/log4j2"
clone_or_reuse https://github.com/teiid/teiid.git "$ROOT/ablots/teiid"
clone_or_reuse https://github.com/weld/core.git "$ROOT/ablots/weld"

clone_or_reuse https://github.com/astropy/astropy.git "$ROOT/swe/astropy" "$ROOT/swe/astropy__astropy"
clone_or_reuse https://github.com/django/django.git "$ROOT/swe/django" "$ROOT/swe/django__django"
clone_or_reuse https://github.com/matplotlib/matplotlib.git "$ROOT/swe/matplotlib" "$ROOT/swe/matplotlib__matplotlib"
clone_or_reuse https://github.com/mwaskom/seaborn.git "$ROOT/swe/seaborn" "$ROOT/swe/mwaskom__seaborn"
clone_or_reuse https://github.com/pallets/flask.git "$ROOT/swe/flask" "$ROOT/swe/pallets__flask"
clone_or_reuse https://github.com/psf/requests.git "$ROOT/swe/requests" "$ROOT/swe/psf__requests"
clone_or_reuse https://github.com/pydata/xarray.git "$ROOT/swe/xarray" "$ROOT/swe/pydata__xarray"
clone_or_reuse https://github.com/pylint-dev/pylint.git "$ROOT/swe/pylint" "$ROOT/swe/pylint-dev__pylint"
clone_or_reuse https://github.com/pytest-dev/pytest.git "$ROOT/swe/pytest" "$ROOT/swe/pytest-dev__pytest"
clone_or_reuse https://github.com/scikit-learn/scikit-learn.git "$ROOT/swe/scikit-learn" "$ROOT/swe/scikit-learn__scikit-learn"
clone_or_reuse https://github.com/sphinx-doc/sphinx.git "$ROOT/swe/sphinx" "$ROOT/swe/sphinx-doc__sphinx"
clone_or_reuse https://github.com/sympy/sympy.git "$ROOT/swe/sympy" "$ROOT/swe/sympy__sympy"
